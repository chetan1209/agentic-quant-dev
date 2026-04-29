# Strategy — Backtest + parameter grid + LLM advisor

Stage 3 of the unified pipeline. Consumes a feature-enriched parquet (from
[`ingestion/`](../ingestion/)) and a `SignalPackage` (which the
[`research/`](../research/) stage's `StrategyReport` is heuristically mapped
into via [`pipeline/adapters.py`](../pipeline/adapters.py)). Outputs a validated
strategy spec, a full backtest report, and a human-readable summary.

The math here is intentionally **dependency-light** — `pandas`, `numpy`,
`pyarrow`. No QuantLib / Zipline / vectorbt.

## What this stage produces

Written to `--output-dir` (the unified pipeline points this at
`data/run_<ts>/`):

| File | Contents |
|---|---|
| `strategy_spec.json` | Best template + parameters (the thing execution consumes) |
| `backtest_report.json` | Trade log, equity curve, full metrics |
| `summary.json` | Aggregate human-readable summary |
| `walk_forward_report.json` (when `--walk-forward`) | Per-window train/test results plus a stitched OOS summary; the genuine out-of-sample number to compare against the in-sample Sharpe |

## Layout

```
strategy/
├── models.py         # Typed dataclasses for inputs & outputs
├── data_loader.py    # Load & validate parquet/csv dataset
├── templates.py      # Strategy templates (currently: threshold_momentum)
├── backtester.py     # Single-parameter backtest runner
├── metrics.py        # Sharpe, drawdown, CAGR, win rate, …
├── evaluator.py      # Parameter grid search & ranking
├── llm_advisor.py    # Optional Gemini-powered grid suggestions / mandate parsing
├── agent.py          # StrategyBuilderAgent orchestrator
├── main.py           # CLI entry point
├── examples/
│   ├── signal_package.json
│   ├── dataset_config.json
│   ├── constraints.json
│   └── generate_sample_data.py
├── tests/
│   └── test_walk_forward.py
└── requirements.txt
```

## Quick start

### Demo (synthetic data, no LLM, no upstream stages)

```bash
# 1. Generate synthetic OHLCV + momentum_5d data
python examples/generate_sample_data.py

# 2. Run the agent
python main.py \
    --signal      examples/signal_package.json \
    --dataset     examples/dataset_config.json \
    --constraints examples/constraints.json \
    --output-dir  outputs/
```

`generate_sample_data.py` produces `examples/sample_data.parquet` with synthetic
OHLCV + a `momentum_5d` column for AAPL/MSFT/GOOG over 2022–2023. The full
pipeline's `--demo` flag invokes exactly this path.

### Programmatic

```python
from models import SignalPackage, DatasetConfig, Constraints
from agent import StrategyBuilderAgent

agent = StrategyBuilderAgent(template_name="threshold_momentum", verbose=True)

spec, report, summary = agent.run(
    signal_package=SignalPackage.from_json("examples/signal_package.json"),
    dataset_config=DatasetConfig.from_json("examples/dataset_config.json"),
    constraints=Constraints.from_json("examples/constraints.json"),
    output_dir="outputs/",
)
print(f"Best Sharpe: {spec.sharpe_ratio:.4f}")
```

## Strategy template: `threshold_momentum`

| Rule | Logic |
|---|---|
| Enter long | `signal_column > entry_threshold` (no open position) |
| Exit — signal | `signal_column < exit_threshold` |
| Exit — time | held for `holding_period` bars |
| Exit — stop loss | price fell `stop_loss` % from entry |
| Exit — take profit | price rose `take_profit` % from entry |
| Position limit | one position per symbol at a time |

The agent evaluates all combinations in the search grid (capped at
`max_strategies`) and picks the one with the highest Sharpe that also clears
`min_trades`.

## Walk-forward (out-of-sample) evaluation

The default grid search is **in-sample**: it tunes parameters on the same
data it reports Sharpe on. That number is a fitting score, not an estimate of
what live trading would have made. `--walk-forward` adds an anchored
walk-forward validation alongside the in-sample fit.

For each window:

1. Take the most recent `--train-window-days` of data ending at the cursor.
2. Run the full grid search on that train slice.
3. Freeze the chosen parameters. Backtest them on the next
   `--test-window-days` of data (which the grid never saw).
4. Advance the cursor by `--step-days` (default = test-window size, so test
   segments do not overlap).

```
[--- train1 ---][test1]
                [--- train2 ---][test2]
                                [--- train3 ---][test3]
                                                ...
```

The aggregate report stitches every test segment's trade log into one OOS
equity curve and computes:

- `mean_in_sample_sharpe` — average IS Sharpe across all windows
- `mean_oos_sharpe` — average OOS Sharpe across all windows
- `stitched_oos_sharpe` — Sharpe of the concatenated OOS trade log
- `overfit_gap` = `mean_in_sample_sharpe - mean_oos_sharpe` (large positive
  values mean the grid is fitting noise)

Run from the strategy directory:

```bash
python main.py \
    --signal      examples/signal_package.json \
    --dataset     examples/dataset_config.json \
    --constraints examples/constraints.json \
    --output-dir  outputs/ \
    --walk-forward \
    --train-window-days 180 \
    --test-window-days  60
```

Or via the unified pipeline:

```bash
python -m pipeline.run_pipeline --demo --walk-forward \
    --train-window-days 180 --test-window-days 60
```

The walk-forward output is written to
`<output-dir>/walk_forward_report.json` and a summary block is printed
alongside the in-sample summary.

## LLM advisor (optional)

[`llm_advisor.py`](llm_advisor.py) adds two Gemini-powered hooks:

1. **`suggest_search_space`** — proposes candidate threshold / holding /
   stop-loss / take-profit values from a free-text signal description.
2. **`suggest_ranking_objective`** — translates a mandate like "minimize
   drawdown" into a Python sort key passed to `rank_strategies()`.

Both fall back to deterministic defaults if `GEMINI_API_KEY` is missing or the
LLM returns unparseable JSON. Configure via `.env`:

```env
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.0-flash
```

## Adding a template

1. Subclass `BaseTemplate` in [`templates.py`](templates.py) and implement
   `generate_signals(df, params, signal_column, price_column)`.
2. Decorate with `@register_template("your_name")`.
3. Pass `--template your_name` at the CLI.

## Adding a metric

Add a function in [`metrics.py`](metrics.py) and call it inside
`compute_metrics()`. The return dict is automatically forwarded to all
outputs.

## Pipeline integration

[`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py) invokes `main.py` as
a subprocess (cwd = this directory) and writes outputs into `data/run_<ts>/`.
The execution stage then reads `backtest_report.json` and emits one IBKR order
per most-recent trade per symbol via
[`backtest_report_to_orders`](../pipeline/adapters.py).

Pass `--skip-backtest` at the top level to re-use an existing
`backtest_report.json`.

## Input JSON reference

### `signal_package.json`

| Key | Type | Description |
|---|---|---|
| `signal_column` | str | Column name for the pre-computed signal |
| `entry_threshold_values` | list[float] | Candidate entry thresholds |
| `exit_threshold_values` | list[float] | Candidate exit thresholds |
| `holding_period_values` | list[int] | Candidate max holding periods (bars) |
| `stop_loss_values` | list[float\|null] | Candidate stop-loss fractions (null = off) |
| `take_profit_values` | list[float\|null] | Candidate take-profit fractions (null = off) |

### `dataset_config.json`

| Key | Type | Description |
|---|---|---|
| `file_path` | str | Path to `.parquet` / `.csv` |
| `date_column` | str | Date column (default `"date"`) |
| `symbol_column` | str | Ticker column (default `"symbol"`) |
| `price_column` | str | Price column (default `"close"`) |
| `start_date` / `end_date` | str \| null | Date filters `YYYY-MM-DD` |
| `symbols` | list[str] \| null | Symbol subset (null = all) |

### `constraints.json`

| Key | Type | Description |
|---|---|---|
| `max_strategies` | int | Max parameter combos to evaluate |
| `min_sharpe` | float | Minimum Sharpe to qualify |
| `min_trades` | int | Minimum trades required |
| `initial_capital` | float | Starting portfolio value ($) |
| `position_size_pct` | float | Fraction of capital per position (0–1) |

## Architecture

```
┌────────────────────────┐
│       main.py (CLI)    │
└───────────┬────────────┘
            │
┌───────────▼─────────────────────────────────┐
│       StrategyBuilderAgent (agent.py)       │
│                                             │
│  validate_inputs → load_dataset             │
│       → get_template → generate_param_grid  │
│       → evaluate_all → rank_strategies      │
│       → package & save outputs              │
└───┬───────┬───────┬───────┬─────────────────┘
    │       │       │       │
 models  data_   templates  evaluator
         loader            → backtester
                           → metrics
```
