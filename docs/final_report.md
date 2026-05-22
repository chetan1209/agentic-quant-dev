# IE421 Group 4 — Agentic AI Quant Developer
### Final Project Report · Spring 2026 · University of Illinois Urbana-Champaign

**Team:** Advait Gaur · Victor Barich · Chetan Tripathi · Yixuan Wang

---

## Table of Contents

1. [The Big Picture — What Did We Build?](#1-the-big-picture)
2. [Why This Matters](#2-why-this-matters)
3. [System Architecture](#3-system-architecture)
4. [Stage-by-Stage Breakdown](#4-stage-by-stage-breakdown)
   - [Stage 1 — Ingestion](#stage-1--ingestion)
   - [Stage 2 — Research](#stage-2--research)
   - [Stage 3 — Strategy](#stage-3--strategy)
   - [Stage 4 — Execution](#stage-4--execution)
   - [Stage 5 — Monitor](#stage-5--monitor)
5. [The MCP Infrastructure Layer](#5-the-mcp-infrastructure-layer)
6. [Deep Technical Details](#6-deep-technical-details)
7. [Live Demo Results](#7-live-demo-results)
8. [What We Learned](#8-what-we-learned)
9. [Team Bios](#9-team-bios)

---

## 1. The Big Picture

Imagine telling an AI: *"Find a profitable trading strategy for Wells Fargo stock and execute it."*

Our system does exactly that — fully autonomously, end-to-end, without a human making a single trading decision.

```
You say:  "Run the full pipeline on WFC"

The system:
  ├── Downloads real exchange data from IEX
  ├── Designs a trading signal using an LLM
  ├── Backtests it, validates it out-of-sample, refines it up to 8 times
  ├── Either approves or blocks the trade (based on statistical rigor)
  ├── If approved: places a real bracket order on Alpaca paper trading
  └── Monitors the open position 24/7, exiting automatically when needed

You do: nothing else.
```

This is not a toy. It connects to real market data, real brokerage APIs (Alpaca, Interactive Brokers), and uses a real 72-billion parameter LLM (Qwen 2.5) to reason about signal quality, market regimes, and exit decisions.

---

## 2. Why This Matters

### For a General Audience

Traditional algorithmic trading requires a team: quants to design signals, engineers to backtest them, risk managers to approve trades, and ops teams to monitor positions. That's expensive, slow, and human-error-prone.

We replaced that entire workflow with five AI agents that talk to each other automatically. The key insight: modern LLMs are good enough at reasoning that they can replace the *judgment* layer — deciding whether a strategy is robust, whether a market regime has changed, whether to exit a position. The deterministic math (backtesting, statistics, order execution) stays in Python. The LLM only handles what LLMs are actually good at: synthesis, interpretation, and structured decision-making.

### For a Technical Audience

The system is built on **Model Context Protocol (MCP)** — Anthropic's open standard for connecting LLMs to external tools. Each agent is an MCP server exposing structured tools. Claude Desktop acts as the orchestrator, calling tools across agents and passing outputs (parquet path → signal package → strategy spec → order) between stages. This means the entire pipeline is driven by natural language with no hardcoded inter-agent glue code.

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CLAUDE DESKTOP (MCP Orchestrator)                    │
│              Natural language → tool calls → structured outputs             │
└───────┬──────────────┬──────────────┬──────────────┬───────────────────────┘
        │              │              │              │              │
        ▼              ▼              ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  INGESTION   │ │  RESEARCH    │ │  STRATEGY    │ │  EXECUTION   │ │   MONITOR    │
│              │ │              │ │              │ │              │ │              │
│ IEX DEEP     │ │ A1: Feature  │ │ Backtest     │ │ Hard gate    │ │ LLM-derived  │
│ pcap parser  │ │    Generator │ │ grid search  │ │ (order_ready)│ │ data spec    │
│              │ │              │ │              │ │              │ │              │
│ → 1-min OHLCV│ │ A2: Feature  │ │ Walk-forward │ │ Alpaca /     │ │ exec()       │
│   parquet    │ │    Computer  │ │ OOS          │ │ IBKR bracket │ │ signal       │
│              │ │    (DCE)     │ │ validation   │ │ orders       │ │ formula      │
│ + Finnhub    │ │              │ │              │ │              │ │              │
│   sentiment  │ │ A3: Signal   │ │ LLM verdict  │ │ Risk manager │ │ HOLD / WARN  │
│              │ │    Designer  │ │ + refinement │ │ position     │ │ EXIT_NOW     │
│              │ │    (NCSA)    │ │ loop (8 iter)│ │ sizing       │ │              │
└──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘
        │              │              │              │              │
        ▼              ▼              ▼              ▼              ▼
   parquet_files/  signal_package  strategy_spec  orders.json   monitor_state
   ticker_data      .json           .json         portfolio      .json
                                                  _snapshot.json
```

### Data Flow

```
IEX pcap (raw exchange feed, ~10 GB/day)
    │
    ▼
1-min OHLCV parquet  ──────────────────────────────────────────────────────┐
    │                                                                       │
    ▼                                                                       │
LLM designs signal formula ─────────────────────────────────┐              │
    │                                                        │              │
    ▼                                                        ▼              ▼
Backtest (IS grid search)                            Monitor re-executes   │
    │                                                signal on live bars    │
    ▼                                                        │              │
Walk-forward OOS validation                                  │              │
    │                                                        ▼              │
    ▼                                                 HOLD / WARN /         │
LLM verdict: YES / NO + fix suggestion               EXIT_NOW decision     │
    │                                                        │              │
    ▼ (if YES)                                               │              │
Bracket order → Alpaca / IBKR ───────────────────────────────              │
    │                                                                       │
    └───────────────────────────────────────────────────────────────────────┘
                         (open position fed back to monitor)
```

---

## 4. Stage-by-Stage Breakdown

### Stage 1 — Ingestion

**What it does:** Downloads raw IEX DEEP pcap files (the actual binary exchange message feed, ~10 GB per day), parses individual trade and order book messages, and aggregates them into per-ticker 1-minute OHLCV parquet files.

**How it works:**

```
IEX Historical Data API
        │
        ▼ (download via Vagrant VM with tcpdump + PyPy)
Raw pcap files  →  parse binary messages  →  CSV (trades + book updates)
        │
        ▼ (parquet_maker.py)
Per-ticker parquet:
  TICKER_trades.parquet        (tick-by-tick: timestamp, price, size)
  TICKER_book_updates.parquet  (top-of-book: bid/ask depth snapshots)
        │
        ▼ (optional enrichment)
Finnhub API → sentiment_summary.csv (daily sentiment aggregates per ticker)
```

**Key technical detail:** The IEX parser runs inside a Vagrant VM because it needs `tcpdump` and works best on Linux with PyPy for speed. The pipeline is fully driven by `run_pipeline.py` with flags for `--skip-download`, `--skip-parse`, and `--overwrite`.

**Output used downstream:** `parquet_files/WFC_trades.parquet` → aggregated to 1-min OHLCV → fed into Research and Strategy agents.

---

### Stage 2 — Research

**What it does:** Takes the raw OHLCV parquet and runs three LLM agents in sequence to design a concrete trading signal with entry/exit thresholds, holding period, and risk parameters.

**The three agents:**

```
┌─────────────────────────────────────────────────────────────────┐
│                        Research Pipeline                        │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │     A1       │    │     A2       │    │       A3         │  │
│  │  Feature     │───▶│  Feature     │───▶│   Researcher     │  │
│  │  Generator   │    │  Computer    │    │                  │  │
│  │              │    │    (DCE)     │    │ Runs 6-10 Python │  │
│  │ LLM proposes │    │              │    │ analyses via     │  │
│  │ candidate    │    │ 11 typed     │    │ exec(), interprets│ │
│  │ features     │    │ computation  │    │ results, emits   │  │
│  │              │    │ families     │    │ trading strategy │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│                                                   │             │
│                                          signal_package.json    │
│                                          (formula, thresholds,  │
│                                           holding period, SL/TP)│
└─────────────────────────────────────────────────────────────────┘
```

**Key design — Deterministic Computation Engine (DCE):** The math never touches the LLM. A1 proposes *what* to compute; A2 classifies each feature into one of 11 typed computation families (rolling stats, momentum, regime detection, etc.) and computes it deterministically in Python. The LLM only handles *planning* and *interpretation*, preventing hallucinated math.

---

### Stage 3 — Strategy

**What it does:** Takes the parquet dataset and autonomously searches for a statistically viable trading strategy through an iterative refinement loop of up to 8 iterations.

**The autonomous loop:**

```
                    ┌─────────────────────────────────┐
                    │     run_strategy_loop()          │
                    │                                  │
              ┌─────▼──────┐                          │
              │  Backtest   │                          │
              │ (IS grid    │  ← try 50+ param combos  │
              │  search)    │                          │
              └─────┬───────┘                          │
                    │ best_params, IS Sharpe            │
                    ▼                                  │
        ┌───────────────────────┐                      │
        │  Walk-Forward OOS     │                      │
        │  Validation           │  ← rolling windows   │
        │                       │    (IS → OOS split)  │
        └───────────┬───────────┘                      │
                    │ OOS Sharpe, overfit_gap,          │
                    │ param_stability, regime_dist      │
                    ▼                                  │
        ┌───────────────────────┐                      │
        │  LLM Verdict          │                      │
        │  (NCSA Qwen 72B)      │                      │
        └───────────┬───────────┘                      │
                    │                                  │
        ┌───────────┼────────────────┐                 │
        ▼           ▼                ▼                 │
     YES /       NO_UNSTABLE     NO_HIGH_RISK          │
   WEAK_YES    → regime filter  → new signal           │
        │       → new signal    → LLM-designed signal  │
        │                ↑                             │
        │                └─────────── retry ───────────┘
        ▼
  strategy_spec.json  (order_ready = true)
```

**Verdict quality filters:**

| Metric | Threshold | What it catches |
|--------|-----------|-----------------|
| OOS Sharpe | ≥ 1.0 for YES, ≥ 0.5 for WEAK_YES | Strategies that lose money out-of-sample |
| Overfit Gap (IS − OOS Sharpe) | < 0.6 = healthy | Curve-fitting to training data |
| Param Stability | > 50% consistent across windows | Parameters that shift too much |
| Positive OOS Windows | > 70% | Strategies that only work in one regime |

**Fix priority order:**
1. Apply regime filter — mask signal to NaN during ADVERSE market windows
2. Cycle through signal registry: `momentum_5d` → `momentum_10d` → `RSI_14` → `MACD` → `volatility`
3. Ask NCSA LLM to design a brand-new signal formula from scratch

---

### Stage 4 — Execution

**What it does:** Reads `strategy_spec.json` and, if `order_ready: true`, submits a bracket order (entry + stop-loss + take-profit) to Alpaca paper trading or Interactive Brokers.

**The hard gate — no LLM can bypass this:**

```python
# This runs in Python before ANY broker call
loop_result = json.loads(Path("strategy/outputs/loop_result.json").read_text())
if not loop_result.get("order_ready", True):
    return {"status": "blocked", "reason": f"verdict={verdict}, order_ready=false"}
```

**Bracket order structure:**

```
Entry: BUY 10 WFC @ market
   ├── Stop-Loss:   SELL 10 WFC @ $74.09  (5% below entry)
   └── Take-Profit: SELL 10 WFC @ $79.38  (5% above entry)
         (OCA group: one fills → other auto-cancels)
```

**Risk checks applied before every order:**

```
Per-order:                        Portfolio-level:
├── Kill switch enabled?          ├── Single-name concentration ≤ 25% of equity
├── Quantity > 0?                 ├── Gross leverage ≤ 2.0×
├── Order notional ≤ $25,000      └── Daily P&L > -$2,000
├── Position notional ≤ $100,000
└── Daily loss within limit
```

**Broker priority chain:** IBKR TWS → Alpaca paper → dry-run (no broker needed)

---

### Stage 5 — Monitor

**What it does:** After a position opens, continuously checks its health by re-executing the signal formula on live market data and routing the result through an LLM to decide HOLD / WARN / EXIT_NOW.

**Signal-agnostic design — how any formula works automatically:**

```
At position open:
  LLM reads signal formula once
      → derives exact data spec:
           bar_size: "1 min"
           lookback_bars: 390
           required_cols: ["open","high","low","close","volume"]
      → saved to monitor_state.json

On every health check:
  1. Fetch live bars (IBKR → Alpaca → parquet fallback)
  2. exec(signal_formula, df)  ← formula runs on fresh data
  3. Compare signal value vs. entry_signal_value
  4. Check stop-loss / take-profit price levels
  5. LLM advisor: HOLD / WARN / EXIT_NOW / RE_RESEARCH / INGEST_MORE
```

**Autonomous cycle routing:**

```
get_position_health()
        │
        ├── stop_loss_hit = true  ──────────────────────▶  EXIT_NOW
        │                                                     │
        ├── signal < exit_threshold (4 consecutive)  ───▶  EXIT_NOW
        │                                                     │
        ├── signal weakening  ──────────────────────────▶   WARN
        │                                                     │
        └── signal healthy   ───────────────────────────▶   HOLD
                                                              │
                                                   wait 15 min → repeat
```

---

## 5. The MCP Infrastructure Layer

**Model Context Protocol (MCP)** is the communication backbone of the entire system. Each agent is a Python subprocess that exposes its capabilities as structured JSON-RPC tools. Claude Desktop loads all five servers at startup from `claude_desktop_config.json` and can call any tool across any agent at any time.

```
claude_desktop_config.json
├── ingestion-agent  → ingestion/mcp_server.py  (port: stdio)
├── research-agent   → research/mcp_server.py   (port: stdio)
├── strategy-agent   → strategy/mcp_server.py   (port: stdio)
├── execution-agent  → execution/mcp_server.py  (port: stdio)
└── monitor-agent    → monitor/mcp_server.py    (port: stdio)
```

**Complete tool reference:**

| Agent | Tool | Description |
|-------|------|-------------|
| ingestion | `ingest_data(tickers, start, end)` | Run IEX pcap pipeline via Vagrant VM |
| ingestion | `get_latest_parquet(ticker)` | Return path to most recent parquet |
| ingestion | `check_data_freshness(ticker)` | Is local data fresh enough to trade? |
| research | `generate_signal(parquet_path, symbol)` | Launch A1→A2→A3, write signal_package.json |
| research | `refine_signal(feedback)` | Refine signal based on strategy feedback |
| strategy | `run_strategy_loop(dataset_path, ...)` | Autonomous 8-iteration refinement loop |
| strategy | `get_loop_result()` | Poll loop status + retrieve final verdict |
| strategy | `run_backtest(dataset_path, ...)` | In-sample grid search, return best params |
| strategy | `run_walk_forward(dataset_path, ...)` | OOS validation across rolling windows |
| strategy | `get_recommendation(output_dir)` | LLM verdict on backtest + walk-forward |
| execution | `place_order(symbol, side, qty, ...)` | Submit bracket order (hard-gated) |
| execution | `get_portfolio_snapshot()` | Cash, equity, positions, daily P&L |
| execution | `close_position(symbol)` | Close an open position |
| monitor | `start_monitor(symbol, signal_column, ...)` | Open position monitor, derive data spec |
| monitor | `get_position_health(symbol)` | Signal value, P&L, stop/target proximity |
| monitor | `run_autonomous_cycle(symbol)` | Full check + routing decision |
| monitor | `get_all_monitors()` | Status of all active monitors |

**Why MCP over a traditional microservices architecture?**

Traditional approach would require REST APIs, service discovery, authentication between services, and a separate orchestration layer. MCP gives all of that for free — Claude itself becomes the orchestrator, tools are self-describing (the LLM knows what each one does from the docstring), and the entire pipeline can be driven by a single natural-language instruction.

---

## 6. Deep Technical Details

### Walk-Forward Validation — Why It Matters

Most backtests overfit. You find parameters that worked on historical data and declare victory. Walk-forward validation is the fix: train on a window, test on the *next* window you've never seen, repeat.

```
Time ─────────────────────────────────────────────────────────────▶

Window 1:  [===== train (180 days) =====][== test (60 days) ==]
Window 2:        [===== train =====][== test ==]
Window 3:              [===== train =====][== test ==]
...
Window 7:                          [===== train =====][== test ==]

Overfit gap = avg(IS Sharpe across all windows) - avg(OOS Sharpe across all windows)
```

A strategy that truly works should have a small overfit gap. If IS Sharpe = 1.5 and OOS Sharpe = 0.3, the gap of 1.2 means you found a fantasy that doesn't exist in real markets.

### Intraday Threshold Scaling

Daily momentum signals and intraday momentum signals are completely different in magnitude. A 5-day momentum of +2% is meaningful on daily bars. On 1-minute bars, a 5-bar (5-minute) "momentum" of +2% would mean the stock moved 2% in 5 minutes — which almost never happens.

Our solution: detect the bar resolution from the parquet, and scale thresholds accordingly.

```python
# If median bar interval < 1 calendar day → intraday data
if median_interval < pd.Timedelta("1D"):
    INTRADAY_SCALE = 1 / 50   # 1-min bars ≈ 1/50th the scale of daily
    intraday_exit_threshold = daily_exit_threshold * INTRADAY_SCALE
```

This threshold is persisted into `loop_result.json` and the monitor uses it automatically when re-executing the signal.

### The Regime Filter

Not all market conditions are created equal. A momentum strategy might work brilliantly in trending markets and destroy capital in choppy ones. The regime filter is a simple but powerful fix:

```python
# Only trade when price is above its 20-day moving average (trending up)
_ma = df.groupby('symbol')['close'].transform(lambda x: x.rolling(20).mean())
_regime = df['close'] > _ma
df['momentum_5d_regime_filtered'] = df['momentum_5d'].where(_regime, other=float('nan'))
```

When `signal = NaN`, no entry is triggered. The backtest only sees trades taken in trending conditions, which dramatically reduces adverse-regime losses.

### Auto-Cancel Before Close (Alpaca GTC Fix)

Alpaca's paper trading API rejects a market sell if open bracket child orders are holding the shares (`held_for_orders` error). Our fix: cancel all open orders for the symbol before placing the market sell.

```python
open_orders = alpaca.get_orders(filter=GetOrdersRequest(
    status=QueryOrderStatus.OPEN, symbols=[symbol]
))
for order in open_orders:
    alpaca.cancel_order_by_id(str(order.id))
time.sleep(1)  # allow cancellation to settle
# now place market sell safely
```

### Real Data Pipeline — Alpaca IEX Feed

For strategy validation, we pull 845 days of real daily OHLCV directly from Alpaca's historical API:

```python
client.get_stock_bars(StockBarsRequest(
    symbol_or_symbols='WFC',
    timeframe=TimeFrame.Day,
    start=datetime(2023, 1, 1),
    end=datetime(2026, 5, 14),
    feed=DataFeed.IEX      # free tier; SIP requires paid subscription
))
# → 845 rows, 9 columns, 45.6 KB on disk as parquet
```

This replaced the original fallback to synthetic `sample_data.parquet` (AAPL/GOOG/MSFT 2022-2023 data), which was causing the strategy loop to optimize parameters for the wrong stock entirely.

---

## 7. Live Demo Results

### WFC Strategy — WEAK_YES Verdict

After switching to 845 days of real WFC daily data, the strategy loop found a viable strategy in 2 iterations:

| Metric | Value |
|--------|-------|
| Signal | `momentum_5d_regime_filtered` |
| Signal Formula | `momentum_5d` masked to NaN when `close < 20d MA` |
| In-Sample Sharpe | 0.29 |
| **OOS Sharpe** | **5.08** |
| Overfit Gap | 1.14 (borderline) |
| Positive OOS Windows | **82.4%** |
| Iterations needed | 2 |
| **Verdict** | **WEAK_YES** |

**Best parameters found:**

```json
{
  "entry_threshold": 0.10,
  "exit_threshold": 0.02,
  "holding_period": 5,
  "stop_loss": null,
  "take_profit": 0.10,
  "signal_column": "momentum_5d_regime_filtered"
}
```

### Live Position Cycle (AAPL, May 2026)

A full autonomous cycle was completed on an AAPL position:

```
Entry:   10 shares AAPL @ $175.06  (signal: RSI = 80.0, above entry threshold)
         ↓
Monitor: 13 health checks over 1.8 hours
         ↓
Exit:    LLM decided EXIT_NOW on persistent signal weakness
         (4 negative signal readings in 6 consecutive checks)
         ↓
Result:  +$3.00 realized P&L  ✓
```

The monitor correctly identified signal degradation before the stop-loss was triggered, resulting in a cleaner exit than waiting for the hard price stop.

### Ticker Screen — Live Signal Detection

We built a real-time screener using the Alpaca IEX feed to identify which stocks currently have the `momentum_5d_regime_filtered` signal firing:

| Symbol | Price | 20d MA | 5d Momentum | Signal |
|--------|-------|--------|-------------|--------|
| **XOM** | $155.89 | $150.71 | **+8.0%** | ✅ Firing |
| **NVDA** | $228.24 | $210.45 | **+6.1%** | ✅ Firing |
| UNH | $394.10 | $369.51 | +3.8% | Above MA, below threshold |
| AAPL | $302.35 | $281.63 | +3.1% | Above MA, below threshold |
| WFC | $73.53 | $79.13 | -8.0% | ❌ Below MA |

---

## 8. What We Learned

**Real data changes everything.** Running the strategy loop on 11 days of intraday data (resampled to 11 daily bars) versus 845 days of real daily history produced completely different results. With 11 days, zero strategies passed quality filters. With 845 days, WEAK_YES on the second iteration.

**LLMs are better at judgment than math.** Every time we let an LLM compute a number directly, it was wrong or inconsistent. Every time we let an LLM *interpret* numbers computed deterministically in Python, it was useful. The architecture reflects this: the Deterministic Computation Engine keeps math out of the LLM's hands.

**The overfit gap is the most important metric.** A strategy with OOS Sharpe of 4.0 and an overfit gap of 12.9 is worthless — it only worked because you looked at the answer sheet. A strategy with OOS Sharpe of 1.2 and a gap of 0.5 is actually tradeable.

**MCP is genuinely a better way to build multi-agent systems.** We tried hard-coded inter-agent calls first. The overhead of writing glue code, handling errors, and maintaining contracts between stages was high. Switching to MCP meant each agent only had to expose clean tools, and Claude handled all the orchestration — including error recovery, retries, and deciding which tool to call next.

---

## 9. Team Bios

---

### Chetan Tripathi
**Strategy Agent & MCP Infrastructure**

Hi, I'm Chetan Tripathi, a sophomore at the University of Illinois Urbana-Champaign studying Industrial Engineering, Computer Science, and Economics, with a strong interest in software engineering and quantitative finance. I'm currently working at Auger, a 100M+ supply chain startup, as a Software Engineer where I build semantic search and AI-powered systems. Previously, I've worked across multiple startups and got my own startup, Cache AI, accepted into the CreateX program with $35K+ in seed funding. I'm actively looking for software engineering and quant roles for Summer 2027.

For this project, I designed and implemented the strategy agent and the MCP server layer — the autonomous backtest + walk-forward + LLM refinement loop that forms the core decision engine of the system, and the five MCP servers that allow Claude to orchestrate the entire pipeline through natural language.

- 📧 **Email:** [chetant2@illinois.edu](mailto:chetant2@illinois.edu)
- 💼 **LinkedIn:** https://www.linkedin.com/in/chetan-tripaathi-85092a217/
- 🐙 **GitHub:** https://github.com/chetan1209

---

### Victor Barich
**Data Ingestion & Market Data Pipeline**

Hi! My name is Victor Barich, and I am a Computer Science student at the University of Illinois Urbana-Champaign, completing my bachelor's degree in May 2027 and planning to continue into a master's program thereafter. My interests include data engineering, AI/ML, and quantitative finance. I currently maintain a 4.0 GPA with coursework in system programming, cloud computing, distributed systems, and AI/ML. From May 2025 to May 2026, I worked at COUNTRY Financial as a Software Development Intern, where I built production data pipelines using Python and CI/CD automation. I will be joining PayPal as a Backend Engineering Intern in Summer 2026 and am interested in internships in software engineering and quantitative finance for Summer 2027.

For this project, I designed and implemented the ingestion stage of our end-to-end agentic trading pipeline. This included building an insider sentiment pipeline using the Finnhub API, an LLM-based ticker selection module, and a high-frequency market data processing pipeline for IEX DEEP PCAP data. The system downloads, parses, and converts raw market data into per-ticker parquet datasets containing trade and order book information for downstream quantitative research and strategy development.

- 💼 **LinkedIn:** https://www.linkedin.com/in/victor-barich/

---

### Advait Gaur
**Research Agent & LLM Signal Design**

Advait is a student at the University of Illinois Urbana-Champaign, majoring in Statistics and Computer Science. His interests lie primarily in Quantitative Research, Machine Learning, and Agentic AI. He is currently interning at Futures First as a market analyst intern, and has previously interned at Share India Securities as a software developer intern. For this project, Advait designed and implemented the research agent — the three-agent LLM pipeline (A1 Feature Generator → A2 Deterministic Computation Engine → A3 Researcher) that analyzes raw market data quantitatively and synthesizes concrete trading signal hypotheses using the NCSA Qwen 72B model.

- 📧 **Email:** [advaitg2@illinois.edu](mailto:advaitg2@illinois.edu)
- 💼 **LinkedIn:** https://www.linkedin.com/in/advait-gaur-0126a8324
- 🐙 **GitHub:** https://github.com/advaitgaur007

---

### Yixuan Wang
**Execution Agent & Risk Management**

*[Yixuan — please fill in your bio here. Below is a placeholder.]*

Yixuan is a student at the University of Illinois Urbana-Champaign with interests in quantitative finance and systems engineering. For this project, Yixuan designed and implemented the execution agent — the full order submission stack including the hard-gated `place_order` system, the Interactive Brokers and Alpaca integrations, the multi-mode position sizer, and the portfolio-level risk manager with concentration, leverage, and daily-loss limits.

- 📧 **Email:** [placeholder@illinois.edu](mailto:placeholder@illinois.edu)
- 💼 **LinkedIn:** *(update link)*
- 🐙 **GitHub:** *(update link)*

---

## Repository & Links

- 📁 **GitLab Repo:** [ie421_hft_spring_2026 / group_04_project](https://gitlab.engr.illinois.edu/ie421_high_frequency_trading_spring_2026/ie421_hft_spring_2026_group_04/group_04_project)
- 📄 **This Report:** `docs/final_report.md`
- 🏗️ **Architecture Diagram:** See [Section 3](#3-system-architecture) above
- 📊 **Per-Stage Docs:** [ingestion/README.md](../ingestion/README.md) · [research/README.md](../research/README.md) · [strategy/README.md](../strategy/README.md) · [execution/README.md](../execution/README.md)

---

*IE421 High Frequency Trading · Spring 2026 · University of Illinois Urbana-Champaign*
