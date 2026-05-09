# IE421 Group 4 — Agentic AI Quant Developer

End-to-end agentic quant pipeline: data ingestion → LLM research → backtest → live execution.

**Team:** Advait Gaur, Victor Barich, Chetan Tripaathi, Yixuan Wang

## Architecture

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  ingestion   │ → │   research   │ → │   strategy   │ → │  execution   │
│  IEX pcaps + │   │  3 LLM       │   │  backtest +  │   │  IBKR paper/ │
│  Finnhub     │   │  agents:     │   │  param grid  │   │  live orders │
│  sentiment   │   │  feature/    │   │  search      │   │              │
│  → parquet   │   │  research/   │   │              │   │              │
│              │   │  strategy    │   │              │   │              │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
       │                  │                  │                  │
       └──────────────────┴──────────────────┴──────────────────┘
                            data/  (shared interchange)
```

Each stage lives in its own top-level directory and was developed on its own branch.
This unified branch wires them into a single runnable pipeline via `pipeline/run_pipeline.py`.

## Repository Layout

| Directory | Source branch | Owner | Role |
|---|---|---|---|
| [`ingestion/`](ingestion/) | `ingestion` | Victor / team | Download IEX DEEP pcaps + Finnhub sentiment, output per-ticker parquet |
| [`research/`](research/) | `Research` | Advait / team | 3-agent LLM pipeline: feature generation → computation → strategy ideation |
| [`strategy/`](strategy/) | `strategy-agent` | Chetan / team | Threshold-momentum backtest + parameter grid search |
| [`execution/`](execution/) | `ibkr-interface` | Yixuan | IBKR order submission + risk checks |
| [`pipeline/`](pipeline/) | (new) | shared | Top-level orchestrator that chains all four stages |
| [`data/`](data/) | (new) | shared | Run artifacts: intermediate parquet, strategy specs, backtest reports |

## Quick Start (Demo Mode — no external services needed)

The demo path uses synthetic OHLCV data and dry-run order submission, so it runs end-to-end on any machine with no Vagrant VM, no API keys, and no TWS connection.

```bash
# 1. Install (single virtualenv covers all stages)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full pipeline in demo mode
python -m pipeline.run_pipeline --demo
```

What `--demo` does:
1. Generates synthetic OHLCV+momentum parquet via `strategy/examples/generate_sample_data.py`
2. **Skips ingestion** (no Vagrant VM needed)
3. **Skips research LLM agents** (no API keys needed)
4. Runs `strategy/main.py` backtest grid search → writes `data/run_<ts>/strategy_spec.json`
5. Runs `execution` adapter in dry-run mode → prints the IBKR order it *would* submit

Expected runtime: ~30s. Final output is a JSON strategy spec plus a printed list of orders.

## Full Pipeline

To run any stage with real services, drop the `--demo` flag and provide the relevant credentials in `.env`:

```bash
# .env
ANTHROPIC_API_KEY=...      # for research/ LLM agents
GEMINI_API_KEY=...         # for strategy/ LLM advisor (optional)
FINNHUB_API_KEY=...        # for ingestion/ sentiment

IBKR_HOST=127.0.0.1
IBKR_PORT=7497             # paper-TWS; 4002 for paper-Gateway
IBKR_CLIENT_ID=1
RISK_MAX_ORDER_NOTIONAL=25000
RISK_MAX_POSITION_NOTIONAL=100000
RISK_MAX_DAILY_LOSS=2000
RISK_ENABLE_KILL_SWITCH=true
```

Then:

```bash
python -m pipeline.run_pipeline \
    --skip-ingestion \              # use already-downloaded parquet in ingestion/parquet_files
    --research-symbol SPY \         # which ticker the research agent analyses
    --backtest-dataset ingestion/parquet_files/AAPL_book_updates.parquet \
    --execute-mode paper            # dry-run | paper | live
```

`--execute-mode paper` requires TWS or IB Gateway running on the configured port and your paper account logged in.

## Per-Stage Documentation

Each stage's original README is preserved:

- [ingestion/README.md](ingestion/README.md) — IEX pcap download + Vagrant VM setup
- [research/README.md](research/README.md) — 3-agent LLM ideation pipeline (see [CLAUDE.md](research/CLAUDE.md) for internals)
- [strategy/README.md](strategy/README.md) — threshold-momentum template, parameter grid, LLM advisor
- [execution/README.md](execution/README.md) — IBKR client, risk manager, CLI

## Testing

```bash
pytest execution/tests/                # IBKR risk manager
pytest strategy/                       # if added
```

## Notes

- The four source branches (`ingestion`, `Research`, `strategy-agent`, `ibkr-interface`) are still active for individual development. This unified branch is the integration target — merge into it when a stage's contract is ready.
- The `data/run_<ts>/` directories accumulate per-run artifacts and are gitignored.
- IBKR execution defaults to paper-only (port 7497). Live trading requires explicit `--execute-mode live` and is intentionally hard to invoke.

## License

MIT
