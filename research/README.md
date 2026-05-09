# Research — 3-agent LLM strategy ideation

Stage 2 of the unified pipeline. Reads the per-ticker parquet from
[`ingestion/`](../ingestion/), runs three LLM agents in sequence to generate
features, compute them deterministically, run quantitative analyses, and emit
a `StrategyReport` with concrete trading hypotheses.

The detailed design notes (state shapes, computation families, prompts, etc.)
live in [`CLAUDE.md`](CLAUDE.md). This README is the user-facing quick start.

## What this stage produces

- `strategy_report.md` — human-readable list of trading strategy ideas with
  entry/exit signals, holding period, risks, and priority. The strategy stage
  consumes this via [`pipeline/adapters.py`](../pipeline/adapters.py).
- (in-memory) An enriched DataFrame with every feature Agent 2 successfully
  computed, plus structured `ResearchInsight` and `TradingStrategy` objects.

## The three agents

| Agent | Role | Key output |
|---|---|---|
| **A1 — Feature Generator** | LLM proposes a catalog of candidate features given the raw bar dataset | `Feature` objects (category, definition, priority) |
| **A2 — Feature Computer** | Classifies each feature into one of 11 computation families and computes it deterministically via the DCE | enriched DataFrame columns |
| **A3 — Researcher** | Plans 6–10 analyses, generates + executes Python for each, interprets results, emits trading strategies | `StrategyReport` |

The deterministic computation engine (DCE) and deterministic research engine
(DRE) under [`tools/`](tools/) keep the *math* outside of the LLM — only the
*plan* and *interpretation* are LLM-generated.

## Layout

```
research/
├── orchestrator.py              # entrypoint — chains A1 → A2 → A3
├── techniques/
│   └── prepare_data.py          # SPY.parquet → resampled bars + base features
├── Agents/
│   ├── A1_feature_generator.py
│   ├── A2_feature_computer.py
│   ├── A3_researcher.py
│   └── prompts.py               # all LLM system prompts
├── tools/
│   ├── DCE/                     # 11 computation families + handlers
│   └── DRE/                     # correlation / regression / regime / sentiment
├── main/                        # exploratory notebooks (not on the pipeline path)
├── strategy_report.md           # last run's output
└── requirements.txt
```

## Quick start

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set API keys

`.env` at the project root:

```env
ANTHROPIC_API_KEY=...        # Claude (claude-sonnet-4-6) for all three agents
GOOGLE_API_KEY=...           # optional: Gemini path
```

### 3. Run

```bash
python orchestrator.py
```

Or programmatically:

```python
from orchestrator import run_pipeline

report = run_pipeline(
    symbol="SPY",
    resolution="3min",
    priority_filter=True,   # only compute high-priority features (faster)
)
```

`priority_filter=False` computes every feature Agent 1 proposes (slow — one LLM
round-trip per feature).

## Input data

The orchestrator expects a parquet of tick-or-bar data at
`ingestion/parquet_files/<symbol>.parquet`. `prepare_data.driver()` resamples it
into N-minute bars and adds base features: `returns`, `volume_imbalance`,
`trade_intensity`, `volatility`, `price_impact`, `signed_volume`.

If you've run the [ingestion stage](../ingestion/README.md) end-to-end, you'll
have a `SPY.parquet` ready.

## Pipeline integration

This stage is invoked by [`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py)
as Stage 2. The orchestrator writes `strategy_report.md`; the top-level pipeline
copies it into `data/run_<ts>/` and the
[`research_report_to_signal_package`](../pipeline/adapters.py) adapter
heuristically maps the prose into a numeric signal grid for the strategy stage.

Pass `--skip-research` (or `--demo`) at the top level to bypass this stage and
re-use the existing `strategy_report.md`.

## Notes

- Every LLM call uses `.with_structured_output(schema=...)` with Pydantic
  models — no free-text parsing.
- Agent 3's `generate_and_execute_code` runs LLM-generated Python via `exec()`
  in a sandboxed namespace `{df, pd, np}`. Treat the research stage as
  *trusted-input only*; don't hand it adversarial DataFrames.
- See [`CLAUDE.md`](CLAUDE.md) for the full architecture (state shapes,
  computation families, design patterns).
