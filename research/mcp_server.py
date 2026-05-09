"""
research/mcp_server.py
----------------------
MCP server wrapping the 3-agent LangGraph research pipeline.

Tools:
    generate_signal   — run full A1→A2→A3 pipeline, return signal_package.json
    refine_signal     — re-run with strategy failure feedback to try a new signal type

The research pipeline requires:
  - ANTHROPIC_API_KEY (for Claude Sonnet in A1, A2, A3)
  - A parquet file of market data (trades from ingestion agent)

On success, writes signal_package.json to research/outputs/ so the
strategy agent can consume it directly.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RESEARCH_DIR.parent
sys.path.insert(0, str(RESEARCH_DIR))

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = RESEARCH_DIR / "outputs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "mcp_server.log"),
        logging.StreamHandler(sys.stderr),
    ],
)
log = logging.getLogger("research-mcp")

# Shared state for background refine_signal calls
_REFINE_STATE: dict = {"status": "idle", "result": None}

mcp = FastMCP("research-agent")

# Default parquet — strategy examples data so the pipeline works without ingestion
_DEFAULT_PARQUET = PROJECT_ROOT / "strategy" / "examples" / "sample_data.parquet"

# ---------------------------------------------------------------------------
# Helper: patch the hardcoded driver() path at runtime
# ---------------------------------------------------------------------------

def _patch_driver(parquet_path: str, resolution: str = "1d"):
    """
    Monkey-patch techniques.prepare_data.driver so it uses the supplied
    parquet path and resolution rather than a hardcoded teammate path.

    The sample_data.parquet from the strategy agent has daily OHLCV bars —
    we fake the IEX tick structure with timestamp=date, price=close, size=volume.
    """
    import pandas as pd
    import numpy as np

    def patched_driver():
        df = pd.read_parquet(parquet_path)

        # ── Case 1: Raw IEX tick data (ingestion agent output) ──────────────
        # Columns: packet_timestamp, message_timestamp, symbol, price, size
        if "price" in df.columns and "packet_timestamp" in df.columns:
            from techniques.prepare_data import aggregate_data
            # Map resolution string to pandas resample alias
            _res_map = {
                "1d": "1D", "1h": "1h", "3min": "3min",
                "1min": "1min", "5min": "5min", "15min": "15min",
            }
            resample_res = _res_map.get(resolution, "1D")
            df = aggregate_data(parquet_path, resample_res)
            # aggregate_data returns: timestamp, open, high, low, close, volume, trade_count

        # ── Case 2: Strategy-agent sample data (OHLCV with date/close) ──────
        elif "close" in df.columns and "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
            for col in ["open", "high", "low"]:
                if col not in df.columns:
                    df[col] = df["close"]
            df["trade_count"] = 1

        # ── Case 3: Already has OHLCV (passthrough) ─────────────────────────
        # (close present but no date column — assume timestamp already set)

        # Compute features the research agents expect
        df["returns"] = np.log(df["close"] / df["close"].shift(1))

        if "high" in df.columns and "low" in df.columns:
            denom = (df["high"] - df["low"]).replace(0, np.nan)
            clv   = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / denom
            df["volume_imbalance"] = clv.fillna(0)
        else:
            df["volume_imbalance"] = 0.0

        if "trade_count" in df.columns:
            df["trade_intensity"] = df["trade_count"].rolling(5).mean().fillna(0)
        else:
            df["trade_intensity"] = 0.0

        df["volatility"] = df["returns"].rolling(20).std().fillna(0)
        df["price_impact"] = (df["returns"].abs() / df.get("volume", pd.Series([1] * len(df))).replace(0, 1)).fillna(0)
        df["signed_volume"] = df.get("volume", pd.Series([0] * len(df))) * np.sign(df["returns"].fillna(0))

        # Add momentum features that strategy agent can use
        df["momentum_5d"]  = df["close"].pct_change(5)
        df["momentum_10d"] = df["close"].pct_change(10)
        df["momentum_20d"] = df["close"].pct_change(20)

        return df.dropna(subset=["close"])

    # Inject into the module
    import techniques.prepare_data as pd_mod
    import Agents.A1_feature_generator as a1_mod
    pd_mod.driver = patched_driver
    a1_mod.driver = patched_driver
    log.info("Patched driver() to use parquet: %s", parquet_path)


def _run_research_pipeline(
    parquet_path: str,
    symbol: str,
    resolution: str,
    failure_feedback: dict | None,
) -> dict:
    """
    Core: patch driver, run A1→A2→A3, return structured signal package.
    """
    _patch_driver(parquet_path, resolution)

    from techniques.prepare_data import driver
    from Agents.A1_feature_generator import agent1, Feature
    from Agents.A2_feature_computer import compute_features_batch
    from Agents.A3_researcher import agent3, Data, StrategyReport

    # Step 1 — load data
    log.info("Loading data from %s", parquet_path)
    raw_df = driver()
    log.info("Raw df shape: %s  cols: %s", raw_df.shape, list(raw_df.columns))

    # Step 2 — Agent 1: feature planning
    log.info("Agent 1: feature planning...")
    a1_input = {"dataframe": raw_df}

    # If we have failure feedback, inject it into the agent's context
    if failure_feedback:
        failure_context = (
            f"\n\nIMPORTANT CONTEXT FROM STRATEGY AGENT (attempt {failure_feedback.get('attempt_number', 1)}):\n"
            f"The previous signal '{failure_feedback.get('signal_column', 'unknown')}' was rejected.\n"
            f"Verdict: {failure_feedback.get('verdict', 'unknown')}\n"
            f"Reason: {failure_feedback.get('failure_summary', '')}\n"
            f"Regime distribution: {failure_feedback.get('regime_distribution', {})}\n"
            f"Please generate a DIFFERENT type of signal that addresses these weaknesses.\n"
            f"If the previous signal was momentum-based and failed in ADVERSE regimes, "
            f"consider mean-reversion, volatility, or volume-based signals instead."
        )
        a1_input["failure_context"] = failure_context
        log.info("Injecting failure feedback: %s", failure_feedback.get("failure_summary", ""))

    result1 = agent1.invoke(a1_input)
    features_data = result1["features_data"]
    log.info("Agent 1: %d features proposed", len(features_data))

    # Step 3 — priority filter
    all_features = [Feature(**row.to_dict()) for _, row in features_data.iterrows()]
    features_to_compute = [
        f for f in all_features
        if f.priority == "high" or f.implementation_feasibility == "high"
    ]
    log.info("Priority filter: %d / %d features selected", len(features_to_compute), len(all_features))

    # Step 4 — Agent 2: compute features (2 batch NCSA calls for all features)
    log.info("Agent 2: batch classify + spec for %d features...", len(features_to_compute))
    current_df, computed = compute_features_batch(features_to_compute, raw_df)
    log.info("Agent 2: %d / %d features computed. df shape: %s",
             len(computed), len(features_to_compute), current_df.shape)

    # Step 5 — Agent 3: strategy generation
    data_obj = Data(columns=list(current_df.columns), time_structure="day")
    log.info("Agent 3: generating strategies...")
    result3    = agent3.invoke({
        "symbol":    symbol,
        "dataframe": current_df,
        "data":      data_obj,
        "features":  computed,
    })
    strategies: StrategyReport = result3["strategies"]
    log.info("Agent 3: %d strategies generated", len(strategies.strategies))

    return strategies, current_df


def _strategies_to_signal_package(
    strategies,
    available_columns: list,
    output_path: Path,
) -> dict:
    """
    Convert a StrategyReport into a signal_package.json the strategy agent can use.
    Picks the highest-priority strategy and maps it to an available column.
    """
    # Formulas for every known signal column.
    # Each formula is a Python snippet where `df` is the OHLCV DataFrame and
    # the result is assigned to df[signal_column].  The strategy agent will
    # exec() this if the column is missing from the parquet.
    SIGNAL_FORMULAS: dict = {
        "momentum_5d":        "df['momentum_5d'] = df.groupby('symbol')['close'].pct_change(5)",
        "momentum_10d":       "df['momentum_10d'] = df.groupby('symbol')['close'].pct_change(10)",
        "momentum_20d":       "df['momentum_20d'] = df.groupby('symbol')['close'].pct_change(20)",
        "returns":            "df['returns'] = df.groupby('symbol')['close'].pct_change()",
        "volatility":         "df['volatility'] = df.groupby('symbol')['close'].transform(lambda x: x.pct_change().rolling(5).std())",
        "realized_vol":       "df['realized_vol'] = df.groupby('symbol')['close'].transform(lambda x: x.pct_change().rolling(10).std())",
        "volume_imbalance":   "df['volume_imbalance'] = df.groupby('symbol')['volume'].transform(lambda x: (x - x.rolling(5).mean()) / (x.rolling(5).std() + 1e-9))",
        "price_impact":       "df['price_impact'] = df.groupby('symbol').apply(lambda g: g['close'].pct_change().abs() / (g['volume'] + 1)).reset_index(level=0, drop=True)",
        "trade_intensity":    "df['trade_intensity'] = df.groupby('symbol')['volume'].transform(lambda x: x / x.rolling(20).mean())",
        "signed_volume":      "df['signed_volume'] = df['volume'] * df.groupby('symbol')['close'].transform(lambda x: x.pct_change().apply(lambda r: 1 if r > 0 else -1))",
        "rsi_14":             "delta = df.groupby('symbol')['close'].transform(lambda x: x.diff()); gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean(); df['rsi_14'] = 100 - (100 / (1 + gain / loss))",
        "macd":               "ema12 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=12).mean()); ema26 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=26).mean()); df['macd'] = ema12 - ema26",
    }

    # Map strategy keywords → available signal columns
    keyword_map = {
        "momentum":       ["momentum_5d", "momentum_10d", "momentum_20d", "returns"],
        "mean_reversion": ["momentum_5d", "returns"],
        "volatility":     ["volatility", "realized_vol"],
        "volume":         ["volume_imbalance", "signed_volume", "trade_intensity"],
        "microstructure": ["volume_imbalance", "price_impact", "trade_intensity"],
        "rsi":            ["rsi_14"],
        "macd":           ["macd"],
    }

    # Sort strategies by priority
    sorted_strats = sorted(
        strategies.strategies,
        key=lambda s: {"high": 0, "medium": 1, "low": 2}.get(s.priority, 99)
    )

    chosen_column = None
    chosen_strategy = None

    for strat in sorted_strats:
        text = (strat.hypothesis + " " + strat.entry_signal).lower()
        for keyword, candidates in keyword_map.items():
            if keyword in text:
                for c in candidates:
                    if c in available_columns:
                        chosen_column = c
                        chosen_strategy = strat
                        break
            if chosen_column:
                break
        if chosen_column:
            break

    # Fallback to momentum_5d if available
    if not chosen_column:
        for col in ["momentum_5d", "returns", "close"]:
            if col in available_columns:
                chosen_column = col
                break

    if not chosen_column:
        raise RuntimeError(f"No usable signal column found. Available: {available_columns}")

    signal_package = {
        "signal_column":          chosen_column,
        "signal_formula":         SIGNAL_FORMULAS.get(chosen_column),
        "entry_threshold_values": [0.005, 0.01, 0.02, 0.03],
        "exit_threshold_values":  [0.0, 0.005, 0.01],
        "holding_period_values":  [5, 10, 20],
        "stop_loss_values":       [0.03, 0.05, None],
        "take_profit_values":     [0.07, 0.10, None],
    }

    output_path.write_text(json.dumps(signal_package, indent=2))
    log.info("Signal package written: %s  signal_column=%s", output_path, chosen_column)

    return {
        "signal_package":    signal_package,
        "chosen_strategy": {
            "name":       chosen_strategy.strategy_name if chosen_strategy else "default",
            "hypothesis": chosen_strategy.hypothesis if chosen_strategy else "",
            "entry":      chosen_strategy.entry_signal if chosen_strategy else "",
            "exit":       chosen_strategy.exit_signal if chosen_strategy else "",
            "priority":   chosen_strategy.priority if chosen_strategy else "medium",
        },
        "all_strategies": [
            {
                "name":     s.strategy_name,
                "priority": s.priority,
                "hypothesis": s.hypothesis,
            }
            for s in strategies.strategies
        ],
        "rejected_ideas": strategies.rejected_ideas or [],
        "researcher_notes": strategies.final_researcher_notes,
        "signal_package_path": str(output_path),
    }


# ---------------------------------------------------------------------------
# Tool 1: generate_signal
# ---------------------------------------------------------------------------

@mcp.tool()
def generate_signal(
    parquet_path: str = "",
    symbol: str = "SPY",
    resolution: str = "1d",
) -> dict:
    """
    Launch the full research pipeline (A1→A2→A3) in the background and return immediately.

    The pipeline uses NCSA-hosted LLMs which take several minutes.  Calling this tool
    starts the job and returns right away — do NOT wait for the job to finish before
    calling run_backtest.  Instead, proceed to run_backtest immediately; it will pick up
    the signal_package.json once the background job writes it (or use the existing one
    if the job is still running).

    Output is written to research/outputs/signal_package.json which the strategy agent
    reads directly.

    Args:
        parquet_path: Path to market data parquet (from ingestion agent).
                      Defaults to strategy/examples/sample_data.parquet.
        symbol:       Ticker symbol for context (e.g. "SPY", "AAPL").
        resolution:   Bar resolution context ("1d", "1h", "3min").
    """
    import threading

    log.info("=" * 60)
    log.info("TOOL: generate_signal  symbol=%s  parquet=%s", symbol, parquet_path or "default")
    log.info("=" * 60)

    parquet_path = parquet_path or str(_DEFAULT_PARQUET)

    if not Path(parquet_path).exists():
        return {
            "status":  "error",
            "message": f"Parquet file not found: {parquet_path}. Run the ingestion agent first.",
        }

    output_path   = LOG_DIR / "signal_package.json"
    existing_signal = None
    if output_path.exists():
        try:
            existing_signal = json.loads(output_path.read_text())
        except Exception:
            pass

    def _run():
        try:
            strategies, enriched_df = _run_research_pipeline(
                parquet_path     = parquet_path,
                symbol           = symbol,
                resolution       = resolution,
                failure_feedback = None,
            )
            _strategies_to_signal_package(
                strategies        = strategies,
                available_columns = list(enriched_df.columns),
                output_path       = output_path,
            )
            log.info("Background generate_signal COMPLETE — signal written to %s", output_path)
        except Exception as exc:
            log.error("Background generate_signal FAILED: %s", exc, exc_info=True)

    thread = threading.Thread(target=_run, daemon=True, name="generate_signal")
    thread.start()

    return {
        "status":  "started",
        "message": (
            f"Research pipeline launched in background (A1→A2→A3 via NCSA {os.environ.get('NCSA_MODEL', 'Qwen/Qwen2.5-VL-72B-Instruct')}). "
            "Expected duration: 8–15 minutes. "
            "The pipeline writes to research/outputs/signal_package.json when done. "
            "Proceed with run_backtest now — it will use the existing signal package "
            "and the background job will refresh it when complete."
        ),
        "signal_package_path": str(output_path),
        "existing_signal": existing_signal,
        "background_running": True,
    }


# ---------------------------------------------------------------------------
# Tool 2: refine_signal  (non-blocking — runs in a background thread)
# ---------------------------------------------------------------------------

def _refine_background(
    failure_feedback: dict,
    parquet_path: str,
    symbol: str,
    attempt_number: int,
) -> None:
    """Background worker for refine_signal."""
    _REFINE_STATE["status"] = "running"
    _REFINE_STATE["result"] = None
    try:
        strategies, enriched_df = _run_research_pipeline(
            parquet_path     = parquet_path,
            symbol           = symbol,
            resolution       = "1d",
            failure_feedback = failure_feedback,
        )

        output_path = LOG_DIR / f"signal_package_attempt{attempt_number}.json"
        result = _strategies_to_signal_package(
            strategies        = strategies,
            available_columns = list(enriched_df.columns),
            output_path       = output_path,
        )

        # Also overwrite the main signal_package.json so strategy agent picks it up
        main_output = LOG_DIR / "signal_package.json"
        main_output.write_text(json.dumps(result["signal_package"], indent=2))

        log.info("-" * 60)
        log.info("refine_signal COMPLETE (attempt %d)  new signal: %s",
                 attempt_number, result["signal_package"]["signal_column"])
        log.info("-" * 60)

        _REFINE_STATE["result"] = {
            "status":         "success",
            "attempt_number": attempt_number,
            **result,
        }
        _REFINE_STATE["status"] = "done"

    except Exception as exc:
        log.error("refine_signal FAILED (attempt %d): %s", attempt_number, exc, exc_info=True)
        _REFINE_STATE["result"] = {
            "status":         "error",
            "message":        str(exc),
            "attempt_number": attempt_number,
        }
        _REFINE_STATE["status"] = "error"


@mcp.tool()
def refine_signal(
    failure_verdict: str,
    failure_summary: str,
    signal_column: str = "",
    regime_distribution: str = "{}",
    param_stability: str = "",
    attempt_number: int = 1,
    parquet_path: str = "",
    symbol: str = "SPY",
) -> dict:
    """
    Re-run the research pipeline with feedback from the strategy agent — non-blocking.

    Launches the full A1→A2→A3 pipeline in a background thread with failure context
    so the LLM agents try a different signal type.  Returns immediately.
    Call get_refine_result to check progress and retrieve the new signal_package.

    Args:
        failure_verdict:      Verdict from get_recommendation (e.g. "NO_UNSTABLE").
        failure_summary:      Plain-English explanation of why the strategy failed.
        signal_column:        The signal column that was rejected.
        regime_distribution:  JSON string of regime counts (e.g. '{"ADVERSE": 4}').
        param_stability:      Stability interpretation ("UNSTABLE", "MODERATELY_STABLE").
        attempt_number:       Which retry this is (1, 2, or 3).
        parquet_path:         Path to market data parquet.
        symbol:               Ticker symbol.
    """
    log.info("=" * 60)
    log.info("TOOL: refine_signal  attempt=%d  verdict=%s  (background)",
             attempt_number, failure_verdict)
    log.info("  Previous signal : %s", signal_column)
    log.info("  Failure summary : %s", failure_summary)
    log.info("=" * 60)

    if attempt_number > 3:
        return {
            "status":  "exhausted",
            "message": "Maximum retries (3) reached. Human intervention required.",
            "attempt_number": attempt_number,
        }

    parquet_path = parquet_path or str(_DEFAULT_PARQUET)

    try:
        regime_dist = json.loads(regime_distribution) if regime_distribution else {}
    except Exception:
        regime_dist = {}

    failure_feedback = {
        "verdict":             failure_verdict,
        "failure_summary":     failure_summary,
        "signal_column":       signal_column,
        "regime_distribution": regime_dist,
        "param_stability":     param_stability,
        "attempt_number":      attempt_number,
    }

    _REFINE_STATE["status"] = "starting"
    thread = threading.Thread(
        target  = _refine_background,
        args    = (failure_feedback, parquet_path, symbol, attempt_number),
        daemon  = True,
        name    = f"refine_signal_attempt{attempt_number}",
    )
    thread.start()

    return {
        "status":  "started",
        "message": (
            f"Research refinement pipeline launched in background (attempt {attempt_number}). "
            f"Runs A1→A2→A3 via NCSA {os.environ.get('NCSA_MODEL', 'Qwen/Qwen2.5-VL-72B-Instruct')}. "
            "Expected duration: 8–15 minutes. "
            "Call get_refine_result to check progress and retrieve the new signal package."
        ),
        "attempt_number":    attempt_number,
        "signal_package_path": str(LOG_DIR / "signal_package.json"),
        "background_running": True,
    }


@mcp.tool()
def get_refine_result() -> dict:
    """
    Check the status of the background refine_signal job and retrieve the result.

    Returns current status (starting / running / done / error / idle) and,
    when done, the full result including the new signal_package.
    Call this after refine_signal — poll every 60–120s until status is 'done'.
    """
    status = _REFINE_STATE.get("status", "idle")
    result = _REFINE_STATE.get("result")

    if status == "idle":
        return {"status": "idle", "message": "No refine_signal job has been started yet."}
    if status in ("starting", "running"):
        return {
            "status":  "running",
            "message": "Refinement pipeline is still running — try again in 120 seconds.",
        }
    if status == "error":
        return {
            "status": "error",
            "error":  (result or {}).get("message", "unknown error"),
        }
    # done
    return {"status": "done", **(result or {})}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
