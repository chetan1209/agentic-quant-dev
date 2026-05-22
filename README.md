# IE421 Group 4 — Agentic AI Quant Developer

An autonomous, LLM-driven quantitative trading pipeline where five AI agents coordinate end-to-end — from raw exchange data ingestion through signal research, strategy validation, live monitoring, and order execution — without a human making any trading decision.

**Team:** Advait Gaur, Victor Barich, Chetan Tripathi, Yixuan Wang

---

## Contributors

**Chetan Tripathi** — Strategy Agent & MCP Infrastructure

Hi, I'm Chetan Tripathi, a sophomore at the University of Illinois Urbana-Champaign studying Industrial Engineering, Computer Science, and Economics, with a strong interest in software engineering and quantitative finance. I'm currently working at Auger, a 100M+ supply chain startup, as a Software Engineer where I build semantic search and AI-powered systems. Previously, I've worked across multiple startups and got my own startup, Cache AI, accepted into the CreateX program with $35K+ in seed funding. I'm actively looking for software engineering and quant roles for Summer 2027.

For this project, I designed and implemented the strategy agent and the MCP server layer for our end-to-end agentic trading pipeline, where the strategy agent is an autonomous refinement loop that takes a raw Parquet dataset as input and iteratively searches for a statistically viable trading strategy — running in-sample grid search backtests, walk-forward validation across multiple time windows, and LLM-driven signal refinement using the NCSA Qwen model, evaluating signals like price momentum and RSI against quality filters including OOS Sharpe ratio, overfit gap, and parameter stability, and automatically applying fixes like regime filters or LLM-designed signals when a verdict is NO, stopping only when a YES or WEAK_YES is reached and a strategy spec is handed off to the execution agent. To power this, I built the MCP (Model Context Protocol) server layer that exposes each agent's capabilities as structured tools callable by Claude, implementing five MCP servers — ingestion, strategy, research, execution, and monitor — each running as a Python subprocess registered in the Claude Desktop config with API keys and broker credentials injected at startup, allowing Claude to orchestrate the entire pipeline through natural language by calling tools like `run_strategy_loop`, `place_order`, and `get_position_health` while each server independently handles interactions with Alpaca's brokerage API, the NCSA LLM endpoint, and the local filesystem in the background.

---

## Architecture

```
┌─────────────┐   ┌─────────────┐   ┌──────────────────────┐   ┌─────────────┐   ┌─────────────┐
│  ingestion  │──▶│  research   │──▶│       strategy       │──▶│  execution  │   │   monitor   │
│             │   │             │   │                      │   │             │   │             │
│ IEX DEEP    │   │ A1: feature │   │ • Backtest grid      │   │ • Hard gate │   │ • LLM data  │
│ pcap parse  │   │ A2: compute │   │   search             │   │   (order_   │   │   spec per  │
│ → 1-min     │   │ A3: signal  │   │ • Walk-forward OOS   │   │   ready)    │   │   signal    │
│   OHLCV     │   │   design    │   │   validation         │   │ • Alpaca /  │   │ • exec()    │
│ parquet     │   │ (NCSA LLM)  │   │ • Autonomous 8-iter  │   │   IBKR      │   │   formula   │
│             │   │             │   │   refinement loop    │   │   bracket   │   │ • IBKR /    │
│             │   │             │   │ • Verdict: YES /     │   │   orders    │   │   Alpaca /  │
│             │   │             │   │   NO_HIGH_RISK / …   │   │             │   │   parquet   │
└─────────────┘   └─────────────┘   └──────────────────────┘   └─────────────┘   └─────────────┘
       │                 │                      │                      │                 │
       └─────────────────┴──────────────────────┴──────────────────────┴─────────────────┘
                                    Claude Desktop (MCP orchestrator)
```

Claude Desktop acts as the orchestrator — it calls each agent as an MCP tool, passes outputs between stages (parquet path → signal package → strategy spec → order), and interprets results.

---

## Repository Layout

| Directory | Owner | Role |
|---|---|---|
| [`ingestion/`](ingestion/) | Victor / team | Download IEX DEEP pcaps via Vagrant VM, parse tick data, aggregate to per-ticker OHLCV parquet |
| [`research/`](research/) | Advait / team | 3-agent LLM pipeline (A1 feature generation → A2 DCE computation → A3 signal design) via NCSA Qwen 72B |
| [`strategy/`](strategy/) | Chetan / team | Autonomous backtest + walk-forward loop, LLM recommendation, signal refinement |
| [`execution/`](execution/) | Yixuan / team | Alpaca paper trading + IBKR order submission, risk manager, hard execution gate |
| [`monitor/`](monitor/) | Chetan / team | Signal-agnostic live position monitoring with LLM-derived data spec |
| [`pipeline/`](pipeline/) | shared | Top-level orchestrator that chains all stages |
| [`parquet_files/`](parquet_files/) | shared | WFC real IEX tick data (4 days, 37,982 trades → 1,568 1-min bars) |

---

## How It Works

### 1. Ingestion — Real IEX Exchange Feed

The ingestion pipeline downloads IEX DEEP pcap files (the actual exchange message feed, ~10 GB/day) inside a Vagrant VM, parses individual trade messages, and aggregates them into 1-minute OHLCV bars saved as parquet. Currently includes 4 days of real WFC data (May 4–7 2026).

### 2. Research — LLM Signal Design

Three agents run in sequence via the NCSA-hosted Qwen 72B model:
- **A1** analyzes the raw OHLCV data and identifies candidate features
- **A2** uses the Deterministic Computation Engine (DCE) to compute features — 11 typed computation families (rolling stats, momentum, regime detection, etc.) executed deterministically from typed specs
- **A3** synthesizes a trading signal: formula, entry/exit thresholds, holding period, stop-loss/take-profit values — all stored in `signal_package.json`

### 3. Strategy — Autonomous Refinement Loop

The strategy agent runs a fully autonomous loop (up to 8 iterations):

```
backtest (grid search) → walk-forward OOS validation → LLM verdict
         ↑                                                    │
         └────────── apply fix and retry ────────────────────┘
```

**Fix priority order:**
1. Apply regime filter — mask signal to NaN during ADVERSE market windows
2. Cycle through signal registry — momentum_5d → momentum_10d → RSI_14 → MACD → volatility → returns
3. Ask NCSA LLM to design a brand-new signal formula from scratch

**Walk-forward validation** splits data into rolling train/test windows. For intraday data (bar interval < 1 day), bar-based windowing is used instead of calendar days, enabling OOS validation on short datasets. The overfit gap (IS Sharpe − OOS Sharpe) is the primary risk metric — gap > 0.6 = `LIKELY_OVERFIT`.

**Verdicts:** `YES` / `NO_HIGH_RISK` / `NO_UNSTABLE` / `NO_LOW_QUALITY`

### 4. Execution — Hard-Gated Order Submission

`place_order()` enforces a **hard code-level gate** before any broker call:

```python
loop_result = json.loads(Path("strategy/outputs/loop_result.json").read_text())
if not loop_result.get("order_ready", True):
    return {"status": "blocked", "reason": f"verdict={verdict}, order_ready=false"}
```

No LLM parameter can bypass this — it is enforced in Python. On approval, real bracket orders (entry + stop-loss + take-profit) are submitted to Alpaca paper trading or IBKR. Priority chain: IBKR → Alpaca → dry-run.

### 5. Monitor — Signal-Agnostic Position Tracking

When a position opens, the monitor calls the NCSA LLM **once** to analyze the signal formula and derive the exact data spec needed (bar type, bar size, lookback). On every subsequent poll, it fetches live bars (IBKR → Alpaca → parquet fallback) and re-executes the signal formula via `exec()` — meaning any formula the strategy loop invents works in monitoring automatically.

---

## Quick Start (Demo Mode)

Runs end-to-end with no Vagrant VM, no IBKR TWS, using existing WFC parquet data and Alpaca paper trading.

```bash
# 1. Clone and install
git clone <repo-url>
cd group_04_project
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Configure Claude Desktop MCP servers
# Copy the block from claude_desktop_config.json.example into your Claude Desktop config

# 3. In Claude Desktop, run:
# "Run the full pipeline on WFC"
```

Claude will call each agent in sequence: ingestion → research → strategy → (execution if YES verdict).

### Environment Variables

Each MCP server is configured via environment variables in `claude_desktop_config.json`:

```bash
# Execution + Monitor
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
ALPACA_PAPER=true

IBKR_HOST=127.0.0.1
IBKR_PORT=7497
IBKR_CLIENT_ID=1

# Research + Strategy + Monitor (NCSA LLM)
NCSA_API_KEY=...
NCSA_MODEL=Qwen/Qwen2.5-VL-72B-Instruct
NCSA_COURSE_NAME=IE-421_chetan

# Risk limits
RISK_MAX_ORDER_NOTIONAL=25000
RISK_MAX_POSITION_NOTIONAL=100000
RISK_MAX_DAILY_LOSS=2000
SIZING_MODE=fixed_quantity
SIZING_FIXED_QUANTITY=10
```

---

## MCP Tools Reference

### ingestion-agent
| Tool | Description |
|---|---|
| `ingest_data(tickers, start_date, end_date)` | Run IEX pcap pipeline via Vagrant VM |
| `get_latest_parquet(ticker)` | Return path to most recent parquet for a ticker |
| `check_data_freshness(ticker, max_age_days)` | Check if local data is fresh enough for trading |

### research-agent
| Tool | Description |
|---|---|
| `generate_signal(parquet_path, symbol, resolution)` | Launch A1→A2→A3 pipeline, write signal_package.json |
| `refine_signal(feedback)` | Refine signal based on strategy feedback |
| `get_refine_result()` | Poll refinement status |

### strategy-agent
| Tool | Description |
|---|---|
| `run_backtest(dataset_path, signal_path, ...)` | In-sample grid search, return best params |
| `run_walk_forward(dataset_path, signal_path, ...)` | OOS validation across rolling windows |
| `get_recommendation(output_dir)` | LLM verdict on backtest + walk-forward results |
| `run_strategy_loop(dataset_path, ...)` | **Autonomous 8-iteration refinement loop** |
| `get_loop_result()` | Poll loop status and retrieve final verdict |
| `get_overfitting_gap()` | Quick check: IS Sharpe vs OOS Sharpe |

### execution-agent
| Tool | Description |
|---|---|
| `place_order(symbol, side, quantity, reference_price, ...)` | Submit bracket order (gated on loop_result.json) |
| `get_portfolio_snapshot()` | Cash, equity, all positions, daily P&L |
| `get_position_status(symbol)` | Status of a specific position |
| `close_position(symbol)` | Close an open position |

### monitor-agent
| Tool | Description |
|---|---|
| `start_monitor(symbol, signal_column, ...)` | Open position monitor, derive data spec via LLM |
| `stop_monitor(symbol)` | Stop monitoring a position |
| `get_position_health(symbol)` | Current signal value, P&L, stop/target status |
| `get_all_monitors()` | Status of all active monitors |

---

## Key Design Decisions

**Hard execution gate** — The execution agent reads `strategy/outputs/loop_result.json` before every order. If `order_ready: false`, the order is rejected in Python regardless of any LLM instruction. This prevents the critical failure mode of placing orders against a NO verdict.

**Bar-based walk-forward** — The original walk-forward used calendar-day windows (`timedelta(days=180)`), which crashes on intraday datasets spanning only a few days. `use_bar_windows=True` uses row-index slicing instead, enabling 7 genuine OOS windows from 4 days of 1-minute WFC data.

**Signal-agnostic monitoring** — Rather than hardcoding logic for each signal type, the monitor stores the signal formula string and re-executes it via `exec()` on every poll. The NCSA LLM is called once at position open to determine what data (bar size, lookback) the formula needs.

**Intraday threshold scaling** — Signal entry/exit thresholds are calibrated per resolution. Daily momentum thresholds (0.5%+) are replaced with intraday-scaled values (~0.03–0.2%) when the dataset's median bar interval is under one calendar day.

---

## Results on WFC (Demo Run — May 4–7 2026)

| Metric | Value |
|---|---|
| Data | 37,982 IEX trades → 1,568 × 1-min OHLCV bars |
| Price range | $78.69 – $81.47 |
| Iterations run | 8 |
| Best signal found | `volatility_normalized_momentum` |
| In-sample Sharpe | 1.61 |
| OOS Sharpe | –14.06 |
| Overfit gap | 16.1 |
| OOS windows positive | 2 / 7 |
| **Final verdict** | **NO_HIGH_RISK — order blocked** |
| Demo trade (Alpaca) | 10 shares WFC @ $75.60, SL $74.09, TP $79.38 |

The system correctly identified that 4 days of intraday data is insufficient to generalize a signal. With several weeks of 1-minute bars (~20,000+ bars), the walk-forward would have enough windows to validate a strategy and potentially approve a trade.

---

## Per-Stage Documentation

- [ingestion/README.md](ingestion/README.md) — IEX pcap download, Vagrant VM setup, ticker selection
- [research/README.md](research/README.md) — A1/A2/A3 agent pipeline, DCE/DRE tools
- [research/CLAUDE.md](research/CLAUDE.md) — Internal architecture and LLM prompt design
- [strategy/README.md](strategy/README.md) — Threshold-momentum template, walk-forward, LLM advisor
- [execution/README.md](execution/README.md) — IBKR client, risk manager, Alpaca integration, CLI

## Testing

```bash
pytest execution/tests/     # risk manager, order service, portfolio, position sizing
pytest strategy/tests/      # walk-forward validation
```

---

## Team

### Advait Gaur

### Victor Barich

<img src="/Photos/Victor_Barich.jpg" alt="Photo of Victor Barich" width="200" style="border-radius: 10px; margin-bottom: 10px;"/>

Hi! My name is Victor Barich, and I am a Computer Science student at the University of Illinois Urbana-Champaign, completing my bachelor’s degree in May 2027 and planning to continue into a master’s program thereafter. My interests include data engineering, AI/ML, and quantitative finance. I currently maintain a 4.0 GPA with coursework in system programming, cloud computing, distributed systems, and AI/ML. From May 2025 to May 2026, I worked at COUNTRY Financial as a Software Development Intern, where I built production data pipelines using Python and CI/CD automation. I will be joining PayPal as a Backend Engineering Intern in Summer 2026 and am interested in internships in software engineering and quantitative finance for Summer 2027.

For this project, I designed and implemented the ingestion stage of our end-to-end agentic trading pipeline. This included building an insider sentiment pipeline using the Finnhub API, an LLM-based ticker selection module, and a high-frequency market data processing pipeline for IEX DEEP PCAP data. The system downloads, parses, and converts raw market data into per-ticker parquet datasets containing trade and order book information for downstream quantitative research and strategy development.


**LinkedIn:** https://www.linkedin.com/in/victor-barich/

### Chetan Tripathi

<img src="/Photos/Chetan_Tripathi.jpeg" alt="Photo of Chetan Tripathi" width="200" style="border-radius: 10px; margin-bottom: 10px;"/>

Hi, I'm Chetan Tripathi, a sophomore at the University of Illinois Urbana-Champaign studying Industrial Engineering, Computer Science, and Economics, with a strong interest in software engineering and quantitative finance. I'm currently working at Auger, a 100M+ supply chain startup, as a Software Engineer where I build semantic search and AI-powered systems. Previously, I've worked across multiple startups and got my own startup, Cache AI, accepted into the CreateX program with $35K+ in seed funding. I'm actively looking for software engineering and quant roles for Summer 2027.

For this project, I designed and implemented the strategy agent and the MCP server layer for our end-to-end agentic trading pipeline, where the strategy agent is an autonomous refinement loop that takes a raw Parquet dataset as input and iteratively searches for a statistically viable trading strategy — running in-sample grid search backtests, walk-forward validation across multiple time windows, and LLM-driven signal refinement using the NCSA Qwen model, evaluating signals like price momentum and RSI against quality filters including OOS Sharpe ratio, overfit gap, and parameter stability, and automatically applying fixes like regime filters or LLM-designed signals when a verdict is NO, stopping only when a YES or WEAK_YES is reached and a strategy spec is handed off to the execution agent. To power this, I built the MCP (Model Context Protocol) server layer that exposes each agent's capabilities as structured tools callable by Claude, implementing five MCP servers — ingestion, strategy, research, execution, and monitor — each running as a Python subprocess registered in the Claude Desktop config with API keys and broker credentials injected at startup, allowing Claude to orchestrate the entire pipeline through natural language by calling tools like `run_strategy_loop`, `place_order`, and `get_position_health` while each server independently handles interactions with Alpaca's brokerage API, the NCSA LLM endpoint, and the local filesystem in the background.

**LinkedIn:** https://www.linkedin.com/in/chetan-tripathi *(update link)*
**GitHub:** https://github.com/chetantripaathi *(update link)*
**Email:** chetant2@illinois.edu

### Yixuan Wang

---

## License

MIT
