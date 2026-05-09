# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

This project uses a local virtualenv at `myenv/` with Python 3.11.

```bash
source myenv/bin/activate
```

A `.env` file is required at the project root with API keys:
- `ANTHROPIC_API_KEY` — for `langchain_anthropic` (Claude claude-sonnet-4-6)
- `GOOGLE_API_KEY` — for `langchain_google_genai` (if using Gemini path)
- Any keys needed for sentiment analysis (news/financial data APIs)

## Running the Pipeline

Run the full pipeline end-to-end from the project root:

```bash
source myenv/bin/activate
python orchestrator.py
```

To invoke programmatically with different settings:

```python
from orchestrator import run_pipeline
report = run_pipeline(symbol="SPY", resolution="3min", priority_filter=True)
```

`priority_filter=True` (default) only runs Agent 2 for features where `priority=="high"` or `implementation_feasibility=="high"`. Set to `False` to compute every feature (slow — one LLM round-trip per feature).

## Architecture Overview

This is a multi-agent LLM pipeline for intraday trading strategy research on SPY tick data (`SPY.parquet`).

### Data Pipeline (`techniques/prepare_data.py`)

The `driver()` function loads `SPY.parquet`, resamples tick data into time bars (currently 3-minute), and computes base features: `returns`, `volume_imbalance`, `trade_intensity`, `volatility`, `price_impact`, `signed_volume`. This DataFrame is the input to the agent pipeline.

### Agent Pipeline (sequential)

**Agent 1 — Feature Generator** (`Agents/A1_feature_generator.py`)
- Input: raw DataFrame from `driver()`
- Uses Claude (structured output) to produce a `FeaturePlannerOutput`: a catalog of `Feature` objects (with metadata like `category`, `derived_from`, `definition`, `priority`, etc.), rejected ideas, and a researcher summary
- Output state keys: `features_data` (DataFrame of feature specs), `research_summary`, `rejected_features`

**Agent 2 — Feature Computer** (`Agents/A2_feature_computer.py`)
- Input: one `Feature` object + the original DataFrame
- Three-node LanGraph graph:
  1. `find_computational_family` — classifies feature into one of 11 computation families (e.g., `rolling_stat`, `lag_shift`, `interaction`)
  2. `generate_family_model` — produces a family-specific Pydantic spec (e.g., `RollingStatModel`)
  3. `compute_feature` — passes spec to `DeterministicComputationEngine` which routes to a handler and appends the feature column to the DataFrame
- Must be invoked once per feature from Agent 1's catalog

**Agent 3 — Researcher** (`Agents/A3_researcher.py`)
- Input: symbol, DataFrame (with computed features), `Data` metadata, list of `Feature` objects
- Four-node graph:
  1. `plan_analyses` — LLM receives df schema/sample/stats + full feature catalog, outputs 6–10 structured `AnalysisTask` objects (each with `analysis_name`, `objective`, `columns_needed`, `approach`)
  2. `generate_and_execute_code` — for each task: LLM generates a self-contained Python snippet (`GeneratedCode`), executed via `exec()` in an isolated namespace `{df, pd, np}`; stdout captured via `io.StringIO`; errors caught and stored without retrying
  3. `interpret_results` — LLM reads all execution outputs and extracts `ResearchInsight` objects plus an overall market characterization (`InterpretedResults`)
  4. `generate_strategies` — LLM uses insights to produce 5–7 `TradingStrategy` objects with entry/exit signals, holding period, risks, and priority (`StrategyReport`)

### Deterministic Computation Engine (DCE) (`tools/DCE/`)

`DeterministicComputationEngine` routes a Pydantic spec model to a handler class. Each of the 11 computation families has its own spec model in `computation_spec_models.py` and a handler file (e.g., `rolling_stat.py`). Handlers receive `df` + unpacked spec fields, call `.compute()` to append the new column, and `.validate_output()`.

The `mapping` dict in `computation_spec_models.py` maps family name strings to their spec model class.

### Deterministic Research Engine (DRE) (`tools/DRE/`)

`DeterministicResearchEngine` routes `ResearchFamily` enum values to analysis classes:
- `FeatureAnalysis` — Pearson/Spearman correlations, quantile analysis, cross-correlation with future returns
- `MicrostructureAnalysis` — Kyle's lambda regression
- `PredictiveModelling` — linear regression, Lasso, logistic regression, random forest
- `RegimeAnalysis` — realized volatility bucketing, K-means, GMM, change-point detection, HMM
- `SentimentAnalysis` — requires `symbol`, `start_time`, `end_time` kwargs

`ResearchSummarizer` compresses raw DRE outputs into LLM-ready dicts (stripping observation-level arrays while preserving all scalar statistics).

### Prompts (`Agents/prompts.py`)

All LLM system prompts live here. Agent 1's prompt defines the feature discovery schema. Agent 2 has two prompts: one for family classification, one for parameter extraction. Agent 3's prompt defines the methodology planning task.

## Key Design Patterns

- **Structured outputs**: All LLM calls use `.with_structured_output(schema=...)` with Pydantic models. Never use free-form text parsing.
- **LangGraph state**: Each agent defines its own `MyState(TypedDict)` — states are not shared across agents.
- **DCE is stateful**: `DeterministicComputationEngine` mutates its internal `self.df` on each `.execute()` call. Call `.get_dataframe()` after execution.
- **Agent 2 processes one feature at a time**: The orchestrator loops, passing `final_df` from call N as `original_df` to call N+1 so the enriched DataFrame accumulates columns correctly.
- **Feature object reconstruction**: Agent 1 stores features as a flat `pd.DataFrame` (`features_data`). The orchestrator reconstructs `Feature` Pydantic objects via `Feature(**row.to_dict())` before passing them to Agent 2 and Agent 3.
- **Import paths**: All code uses `from Agents.X import ...` and `from tools.X import ...` with the project root on `sys.path`. Run everything from the project root.
