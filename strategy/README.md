# Strategy Builder Agent

A **modular, dependency-light** Python agent that consumes processed market
data and outputs a validated strategy configuration, full backtest report,
and human-readable summary.

This is **Stage 2** in a multi-agent quant pipeline. Stage 1 (upstream data
ingestion) is handled by the
[IEX Downloader/Parser](https://gitlab.engr.illinois.edu/shared_code/iexdownloaderparser).

---

## Project Structure

```
agentic_quant_dev/
├── models.py          # Typed dataclasses for inputs & outputs
├── data_loader.py     # Load & validate parquet/csv dataset
├── templates.py       # Strategy template(s) (threshold_momentum)
├── backtester.py      # Single-parameter backtest runner
├── metrics.py         # Sharpe, drawdown, CAGR, win rate, …
├── evaluator.py       # Parameter grid search & ranking
├── agent.py           # Top-level orchestrator (StrategyBuilderAgent)
├── main.py            # CLI entry point
└── examples/
    ├── signal_package.json       # Sample signal + search space
    ├── dataset_config.json       # Sample dataset config
    ├── constraints.json          # Sample backtest constraints
    └── generate_sample_data.py   # Creates examples/sample_data.parquet
```

**Outputs** (written to `--output-dir`, default `outputs/`):

| File | Contents |
|---|---|
| `strategy_spec.json` | Best strategy template + parameters |
| `backtest_report.json` | Trade log, equity curve, metrics |
| `summary.json` | Human-readable aggregate summary |

---

## Requirements

```bash
pip install pandas numpy pyarrow
```

> Only `pandas`, `numpy`, and `pyarrow` (for Parquet I/O) are required.
> No QuantLib, Zipline, or other heavy finance libraries.

---

## Quick Start

### 1 · Generate sample data

```bash
python examples/generate_sample_data.py
```

This creates `examples/sample_data.parquet` with synthetic OHLCV +
`momentum_5d` data for AAPL, MSFT, and GOOG over 2022–2023.

### 2 · Run the agent

```bash
python main.py \
    --signal      examples/signal_package.json \
    --dataset     examples/dataset_config.json \
    --constraints examples/constraints.json \
    --output-dir  outputs/
```

Add `--verbose` to see per-backtest progress.

### 3 · Inspect outputs

```bash
cat outputs/summary.json
cat outputs/strategy_spec.json
```

---

## Programmatic Usage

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
print(f"Total trades: {report.metrics['total_trades']}")
```

---

## Strategy Template: `threshold_momentum`

| Rule | Logic |
|---|---|
| **Enter long** | `signal_column > entry_threshold` (no open position) |
| **Exit — signal** | `signal_column < exit_threshold` |
| **Exit — time** | position held for `holding_period` bars |
| **Exit — stop loss** | price fell `stop_loss` % from entry |
| **Exit — take profit** | price rose `take_profit` % from entry |
| **Position limit** | one position per symbol at a time |

### Signal Package JSON

```json
{
  "signal_column": "momentum_5d",
  "entry_threshold_values": [0.01, 0.02, 0.03],
  "exit_threshold_values":  [0.0, 0.005],
  "holding_period_values":  [5, 10, 20],
  "stop_loss_values":       [0.03, 0.05, null],
  "take_profit_values":     [0.07, 0.10, null]
}
```

The agent evaluates all combinations (up to `max_strategies`) and selects
the one with the highest Sharpe ratio that also passes `min_trades`.

---

## Extending the Agent

### Add a new template

1. Open `templates.py`
2. Write a class that subclasses `BaseTemplate` and implements
   `generate_signals(df, params, signal_column, price_column)`
3. Decorate it with `@register_template("your_template_name")`
4. Pass `--template your_template_name` at the CLI

### Add a new metric

Open `metrics.py`, add a function, and call it inside `compute_metrics()`.
The return dict is automatically forwarded to all outputs.

---

## Architecture Diagram

```
┌───────────────────────────────────────┐
│          main.py  (CLI)               │
└─────────────────┬─────────────────────┘
                  │ runs
                  ▼
┌─────────────────────────────────────────────────────┐
│              StrategyBuilderAgent (agent.py)         │
│                                                     │
│  validate_inputs → load_dataset → get_template      │
│       → generate_param_grid → evaluate_all          │
│       → rank_strategies → package & save outputs    │
└──────┬──────────┬──────────┬──────────┬─────────────┘
       │          │          │          │
  models.py  data_loader  templates  evaluator.py
              .py          .py       → backtester.py
                                     → metrics.py
```

---

## Input JSON Reference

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
| `file_path` | str | Relative or absolute path to `.parquet` / `.csv` |
| `date_column` | str | Name of the date column (default: `"date"`) |
| `symbol_column` | str | Name of the ticker column (default: `"symbol"`) |
| `price_column` | str | Name of the price column (default: `"close"`) |
| `start_date` | str \| null | Filter start date `YYYY-MM-DD` |
| `end_date` | str \| null | Filter end date `YYYY-MM-DD` |
| `symbols` | list[str] \| null | Subset of symbols (null = all) |

### `constraints.json`

| Key | Type | Description |
|---|---|---|
| `max_strategies` | int | Max parameter combinations to evaluate |
| `min_sharpe` | float | Minimum Sharpe ratio to qualify |
| `min_trades` | int | Minimum trades required |
| `initial_capital` | float | Starting portfolio value ($) |
| `position_size_pct` | float | Fraction of capital per position (0–1) |
