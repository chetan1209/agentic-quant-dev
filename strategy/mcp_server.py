"""
mcp_server.py
-------------
MCP server that exposes the Strategy Builder Agent as callable tools.

Run with:
    cd strategy && python mcp_server.py

Or register in Claude Desktop / any MCP host via:
    {
      "command": "python",
      "args": ["/absolute/path/to/strategy/mcp_server.py"]
    }

Tools exposed:
    run_backtest       -- in-sample grid search, returns best params + metrics
    run_walk_forward   -- walk-forward validation, returns OOS Sharpe + overfit gap
    get_recommendation -- builds structured analysis, calls Claude to reason over it,
                          returns qualitative verdict + one-line reason + fix suggestion.
                          Falls back to mechanical threshold logic if Claude unavailable.
    get_overfitting_gap -- quick check: IS Sharpe vs OOS Sharpe from last WF run
"""

from __future__ import annotations

import copy
import json
import logging
import os
import statistics
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import urllib.error
import urllib.request

# Allow flat imports (agent.py, models.py, etc.) from strategy/
STRATEGY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STRATEGY_DIR))

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging — writes to outputs/mcp_server.log so the user can tail -f it
# ---------------------------------------------------------------------------
LOG_DIR = STRATEGY_DIR / "outputs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "mcp_server.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stderr),  # also visible in MCP host logs
    ],
)
log = logging.getLogger("strategy-mcp")

from models import Constraints, DatasetConfig, SignalPackage
from agent import StrategyBuilderAgent
from templates import get_template
from data_loader import load_dataset
from evaluator import walk_forward_evaluate

mcp = FastMCP("strategy-agent")

# Default paths — all absolute so the server works regardless of cwd
_DEFAULT_SIGNAL      = STRATEGY_DIR / "examples" / "signal_package.json"
_DEFAULT_CONSTRAINTS = STRATEGY_DIR / "examples" / "constraints.json"
_DEFAULT_OUTPUT_DIR  = STRATEGY_DIR / "outputs"
_DEFAULT_PARQUET     = STRATEGY_DIR / "examples" / "sample_data.parquet"

# Orchestrator reasoning prompt — sent as system message in get_recommendation
_ORCHESTRATOR_PROMPT = (STRATEGY_DIR / "orchestrator_prompt.md").read_text()

# NCSA API credentials — load from strategy/.env or environment
from dotenv import load_dotenv
load_dotenv(STRATEGY_DIR / ".env")

_NCSA_URL     = "https://chat.illinois.edu/api/chat-api/chat"
_NCSA_API_KEY = (
    os.environ.get("NCSA_API_KEY", "").strip()
    or os.environ.get("NCSA_CHAT_API_KEY", "").strip()
)
_NCSA_MODEL   = os.environ.get("NCSA_MODEL", "").strip() or "Qwen/Qwen2.5-VL-72B-Instruct"
_NCSA_COURSE  = os.environ.get("NCSA_COURSE_NAME", "IE-421_chetan").strip()
_HAS_NCSA     = bool(_NCSA_API_KEY)

if not _HAS_NCSA:
    log.warning("NCSA_API_KEY not set — get_recommendation will use mechanical fallback")


def _call_ncsa_recommendation(system_prompt: str, user_message: str) -> str:
    """
    Call the NCSA chat API (non-streaming) and return the assistant text.
    Response format: {"message": "...", "contexts": [...]}
    Raises on failure so callers can catch and fall back.
    """
    payload = {
        "model":          _NCSA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "api_key":        _NCSA_API_KEY,
        "course_name":    _NCSA_COURSE,
        "stream":         False,
        "temperature":    0.1,
        "retrieval_only": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        _NCSA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()

    if not raw:
        raise ValueError("NCSA returned empty response body")

    obj = json.loads(raw)           # parse outer envelope
    if isinstance(obj, dict) and obj.get("error"):
        raise ValueError(f"NCSA error: {obj['error']}")

    # Extract text — Illinois shape: {"message": "..."}
    text = None
    if isinstance(obj, dict):
        text = obj.get("message")
        if not text:
            choices = obj.get("choices", [])
            if choices:
                text = (choices[0].get("message") or {}).get("content")
        if not text:
            for key in ("response", "text", "content", "answer", "output"):
                text = obj.get(key)
                if text:
                    break
    if not text:
        raise ValueError(f"Could not extract text from NCSA response: {raw[:200]}")
    return text.strip()


# ---------------------------------------------------------------------------
# Tool 1: run_backtest
# ---------------------------------------------------------------------------

@mcp.tool()
def run_backtest(
    dataset_path: str = "",
    signal_path: str = "",
    constraints_path: str = "",
    signal_description: str = "5-day price momentum",
    asset_class: str = "equities",
    use_llm_search_space: bool = False,
    mandate: str = "",
    output_dir: str = "",
) -> dict:
    """
    Run the in-sample strategy grid search and return the best strategy.

    The research agent's signal_package.json feeds directly into signal_path.
    The ingestion agent's parquet file feeds directly into dataset_path.
    If either is empty, falls back to strategy/examples/ defaults.

    Returns the best strategy params, all key metrics, and the path to
    backtest_report.json so the execution agent can read it.

    Args:
        dataset_path:         Path to .parquet dataset from the ingestion agent.
        signal_path:          Path to signal_package.json from the research agent.
        constraints_path:     Path to constraints.json.
        signal_description:   Plain-English description of the signal for the LLM.
        asset_class:          Asset class context for the LLM (e.g. "equities").
        use_llm_search_space: If True, ask Gemini to propose parameter ranges.
        mandate:              Investment objective for LLM ranking (e.g. "minimize drawdown").
        output_dir:           Where to write output JSON files.
    """
    log.info("=" * 60)
    log.info("TOOL: run_backtest called")
    log.info("  signal_description : %s", signal_description)
    log.info("  asset_class        : %s", asset_class)
    log.info("  use_llm_search     : %s", use_llm_search_space)
    log.info("  mandate            : %s", mandate or "(none)")
    log.info("=" * 60)

    signal_package = SignalPackage.from_json(str(signal_path or _DEFAULT_SIGNAL))
    dataset_config = (
        DatasetConfig(file_path=dataset_path)
        if dataset_path
        else DatasetConfig(file_path=str(_DEFAULT_PARQUET))
    )
    constraints    = Constraints.from_json(str(constraints_path or _DEFAULT_CONSTRAINTS))
    out_dir        = str(output_dir or _DEFAULT_OUTPUT_DIR)

    log.info("Dataset  : %s", dataset_config.file_path)
    log.info("Signal   : %s", signal_package.signal_column)
    log.info("Output   : %s", out_dir)

    agent = StrategyBuilderAgent(
        template_name="threshold_momentum",
        verbose=False,
        mandate=mandate,
        use_llm_search_space=use_llm_search_space,
        signal_description=signal_description,
        asset_class=asset_class,
    )

    spec, report, summary = agent.run(
        signal_package=signal_package,
        dataset_config=dataset_config,
        constraints=constraints,
        output_dir=out_dir,
    )

    log.info("-" * 60)
    log.info("run_backtest COMPLETE")
    log.info("  Sharpe       : %.4f", report.metrics["sharpe_ratio"])
    log.info("  CAGR         : %.2f%%", report.metrics["cagr_pct"])
    log.info("  Max Drawdown : %.2f%%", report.metrics["max_drawdown_pct"])
    log.info("  Total Trades : %d", report.metrics["total_trades"])
    log.info("  Best Params  : %s", spec.params)
    log.info("-" * 60)

    return {
        "status": "success",
        "best_params": spec.params,
        "metrics": {
            "sharpe_ratio":          report.metrics["sharpe_ratio"],
            "cagr_pct":              report.metrics["cagr_pct"],
            "max_drawdown_pct":      report.metrics["max_drawdown_pct"],
            "total_return_pct":      report.metrics["total_return_pct"],
            "win_rate_pct":          report.metrics["win_rate_pct"],
            "total_trades":          report.metrics["total_trades"],
            "final_portfolio_value": report.metrics["final_portfolio_value"],
        },
        "strategies_evaluated":  summary.total_strategies_evaluated,
        "strategies_passing":    summary.strategies_passing_filters,
        "signal_column":         summary.signal_column,
        "output_dir":            out_dir,
        "backtest_report_path":  str(Path(out_dir) / "backtest_report.json"),
        "strategy_spec_path":    str(Path(out_dir) / "strategy_spec.json"),
    }


# ---------------------------------------------------------------------------
# Tool 2: run_walk_forward
# ---------------------------------------------------------------------------

@mcp.tool()
def run_walk_forward(
    dataset_path: str = "",
    signal_path: str = "",
    constraints_path: str = "",
    train_window_days: int = 180,
    test_window_days: int = 60,
    output_dir: str = "",
) -> dict:
    """
    Run walk-forward validation on the strategy.

    Splits historical data into rolling train/test windows. Finds the best
    params on each training window, then tests those frozen params on the
    next unseen window. Returns OOS Sharpe and the overfit gap.

    A large overfit gap (> 0.5) means the strategy was tuned too tightly to
    historical data and should NOT be trusted for live trading.

    Args:
        dataset_path:       Path to .parquet dataset from the ingestion agent.
        signal_path:        Path to signal_package.json from the research agent.
        constraints_path:   Path to constraints.json.
        train_window_days:  Days of data to find best params on (default 180).
        test_window_days:   Days of unseen data to validate on (default 60).
        output_dir:         Where to write walk_forward_report.json.
    """
    log.info("=" * 60)
    log.info("TOOL: run_walk_forward called")
    log.info("  train_window_days : %d", train_window_days)
    log.info("  test_window_days  : %d", test_window_days)
    log.info("=" * 60)

    signal_package = SignalPackage.from_json(str(signal_path or _DEFAULT_SIGNAL))
    dataset_config = (
        DatasetConfig(file_path=dataset_path)
        if dataset_path
        else DatasetConfig(file_path=str(_DEFAULT_PARQUET))
    )
    constraints    = Constraints.from_json(str(constraints_path or _DEFAULT_CONSTRAINTS))
    out_dir        = Path(output_dir or _DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df       = load_dataset(dataset_config, required_columns=[signal_package.signal_column],
                            signal_formula=signal_package.signal_formula)
    template = get_template("threshold_momentum")

    wf_report = walk_forward_evaluate(
        df=df,
        template=template,
        signal_package=signal_package,
        constraints=constraints,
        dataset_config=dataset_config,
        train_window_days=train_window_days,
        test_window_days=test_window_days,
    )

    report_path = out_dir / "walk_forward_report.json"
    report_path.write_text(json.dumps(wf_report, indent=2, default=str))

    agg = wf_report["aggregate"]
    log.info("-" * 60)
    log.info("run_walk_forward COMPLETE")
    log.info("  Windows          : %d", wf_report["config"]["n_windows"])
    log.info("  Mean IS Sharpe   : %.4f", agg["mean_in_sample_sharpe"])
    log.info("  Mean OOS Sharpe  : %.4f", agg["mean_oos_sharpe"])
    log.info("  Overfit Gap      : %.4f", agg["overfit_gap"])
    log.info("  Trust Verdict    : %s", (
        "TRUSTWORTHY"    if agg["overfit_gap"] < 0.3 else
        "BORDERLINE"     if agg["overfit_gap"] < 0.6 else
        "LIKELY_OVERFIT"
    ))
    log.info("-" * 60)

    return {
        "status":                "success",
        "n_windows":             wf_report["config"]["n_windows"],
        "mean_in_sample_sharpe": agg["mean_in_sample_sharpe"],
        "mean_oos_sharpe":       agg["mean_oos_sharpe"],
        "stitched_oos_sharpe":   agg["stitched_oos_sharpe"],
        "stitched_oos_return":   agg["stitched_oos_total_return_pct"],
        "stitched_oos_drawdown": agg["stitched_oos_max_drawdown_pct"],
        "stitched_oos_trades":   agg["stitched_oos_total_trades"],
        "overfit_gap":           agg["overfit_gap"],
        "trust_verdict": (
            "TRUSTWORTHY"    if agg["overfit_gap"] < 0.3  else
            "BORDERLINE"     if agg["overfit_gap"] < 0.6  else
            "LIKELY_OVERFIT"
        ),
        "walk_forward_report_path": str(report_path),
    }


# ---------------------------------------------------------------------------
# Tool 3: get_recommendation
# ---------------------------------------------------------------------------

@mcp.tool()
def get_recommendation(output_dir: str = "") -> dict:
    """
    Analyse strategy outputs and return a verdict with qualitative reasoning.

    Builds a structured analysis from the output files, then passes it to
    Claude (claude-sonnet-4-6) with orchestrator_prompt.md as the system prompt
    so the LLM reasons over regime distribution, param stability, seasonality,
    and signal health — not just threshold checks.

    Falls back to mechanical threshold logic if:
      - anthropic package is not installed
      - backtest_report.json is missing (walk-forward not yet run)
      - Claude API call fails for any reason

    Call this after both run_backtest and run_walk_forward have completed.

    Args:
        output_dir: Directory where strategy outputs were written.
    """
    out_dir      = Path(output_dir or _DEFAULT_OUTPUT_DIR)
    summary_path = out_dir / "summary.json"
    wf_path      = out_dir / "walk_forward_report.json"
    report_path  = out_dir / "backtest_report.json"

    log.info("=" * 60)
    log.info("TOOL: get_recommendation called")
    log.info("=" * 60)

    if not summary_path.exists():
        log.warning("No summary.json found — run_backtest must be called first")
        return {"status": "error", "message": "No summary.json found. Run run_backtest first."}

    # ------------------------------------------------------------------
    # LLM path — requires all three output files + anthropic installed
    # ------------------------------------------------------------------
    if _HAS_NCSA and wf_path.exists() and report_path.exists():
        analysis = _build_analysis(out_dir)

        log.info("  Param stability  : %s (%.1f%%)",
                 analysis["param_stability"]["interpretation"],
                 analysis["param_stability"]["stability_score_pct"])
        log.info("  Best quarter     : %s", analysis["seasonality"]["best_quarter"])
        log.info("  OOS trend        : %s", analysis["patterns"]["oos_trend"])
        log.info("  Regimes          : %s", analysis["patterns"]["regime_distribution"])
        log.info("Calling NCSA (%s) for qualitative reasoning …", _NCSA_MODEL)

        user_message = (
            "Here is the strategy analysis data. Reason over it using your instructions "
            "and return your verdict as a JSON object with exactly these fields:\n\n"
            "{\n"
            '  "verdict": "one of: STRONG_YES, WEAK_YES, NO_UNSTABLE, NO_WEAK_SIGNAL, NO_HIGH_RISK",\n'
            '  "one_line_reason": "the single biggest factor driving this verdict",\n'
            '  "evidence": ["bullet 1", "bullet 2", "bullet 3"],\n'
            '  "most_important_improvement": "one specific actionable change",\n'
            '  "recommended_position_size_pct": 0.0\n'
            "}\n\n"
            "Return only valid JSON. No markdown fences.\n\n"
            f"Strategy analysis:\n{json.dumps(analysis, indent=2, default=str)}"
        )

        llm_result = None
        try:
            raw_text = _call_ncsa_recommendation(_ORCHESTRATOR_PROMPT, user_message)
            # Strip <think>...</think> blocks from reasoning models
            if "<think>" in raw_text:
                end = raw_text.rfind("</think>")
                if end != -1:
                    raw_text = raw_text[end + len("</think>"):].strip()
            # Strip markdown fences
            if raw_text.startswith("```"):
                lines = raw_text.splitlines()
                inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                raw_text = "\n".join(inner).strip()
            # Find first JSON object
            s, e = raw_text.find("{"), raw_text.rfind("}")
            if s != -1 and e > s:
                raw_text = raw_text[s:e + 1]
            llm_result = json.loads(raw_text)
        except Exception as exc:
            log.warning("NCSA API call failed (%s) — falling back to mechanical verdict", exc)

        if llm_result:
            log.info("-" * 60)
            log.info("get_recommendation COMPLETE (llm)")
            log.info("  Verdict      : %s", llm_result.get("verdict"))
            log.info("  Reason       : %s", llm_result.get("one_line_reason", ""))
            for i, bullet in enumerate(llm_result.get("evidence", []), 1):
                log.info("  Evidence %d   : %s", i, bullet)
            log.info("  Fix          : %s", llm_result.get("most_important_improvement", ""))
            log.info("  Position sz  : %.0f%%",
                     llm_result.get("recommended_position_size_pct", 0) * 100)
            log.info("-" * 60)
            return {
                "status":                        "success",
                "reasoning_source":              "llm",
                "verdict":                       llm_result["verdict"],
                "one_line_reason":               llm_result.get("one_line_reason"),
                "evidence":                      llm_result.get("evidence", []),
                "most_important_improvement":    llm_result.get("most_important_improvement"),
                "recommended_position_size_pct": llm_result.get("recommended_position_size_pct", 0.0),
                "analysis_summary": {
                    "in_sample_sharpe":    analysis["overall"]["in_sample_sharpe"],
                    "oos_sharpe":          analysis["overall"]["oos_sharpe"],
                    "overfit_gap":         analysis["overall"]["overfit_gap"],
                    "param_stability":     analysis["param_stability"]["interpretation"],
                    "oos_trend":           analysis["patterns"]["oos_trend"],
                    "regime_distribution": analysis["patterns"]["regime_distribution"],
                    "signal_regularity":   analysis["signal_health"]["signal_firing_regularity"],
                },
                "strategy_spec_path":   str(out_dir / "strategy_spec.json"),
                "backtest_report_path": str(out_dir / "backtest_report.json"),
            }

    # ------------------------------------------------------------------
    # Mechanical fallback — hardcoded thresholds, no LLM
    # ------------------------------------------------------------------
    summary = json.loads(summary_path.read_text())
    m       = summary["best_metrics"]

    sharpe       = m.get("sharpe_ratio", 0)
    drawdown     = m.get("max_drawdown_pct", 999)
    total_trades = m.get("total_trades", 0)
    cagr         = m.get("cagr_pct", 0)
    win_rate     = m.get("win_rate_pct", 0)

    issues = []
    if total_trades < 10:
        issues.append(f"Only {total_trades} trades — not statistically meaningful (need >= 10)")
    if total_trades < 20:
        issues.append(f"Only {total_trades} trades — Sharpe may not be reliable (need >= 20)")
    if win_rate > 70:
        issues.append(f"Win rate {win_rate:.1f}% is suspiciously high — possible overfit")
    if sharpe > 4.0:
        issues.append(f"Sharpe {sharpe:.2f} is unrealistically high — likely overfit")
    if drawdown > 10:
        issues.append(f"Max drawdown {drawdown:.1f}% exceeds hard limit of 10%")
    if cagr > 0 and drawdown > 0 and (cagr / drawdown) < 0.5:
        issues.append(f"CAGR/drawdown ratio {cagr/drawdown:.2f} is poor (need >= 0.5)")

    overfit_gap = None
    oos_sharpe  = None
    wf_verdict  = "NOT_RUN"
    if wf_path.exists():
        wf          = json.loads(wf_path.read_text())
        agg         = wf.get("aggregate", {})
        overfit_gap = agg.get("overfit_gap")
        oos_sharpe  = agg.get("stitched_oos_sharpe")
        if overfit_gap is not None and overfit_gap > 0.6:
            issues.append(f"Overfit gap {overfit_gap:.2f} is large — OOS performance not reliable")
        wf_verdict = (
            "TRUSTWORTHY"        if overfit_gap is not None and overfit_gap < 0.3 else
            "BORDERLINE"         if overfit_gap is not None and overfit_gap < 0.6 else
            "LIKELY_OVERFIT"     if overfit_gap is not None else
            "NOT_RUN"
        )

    hard_fail = total_trades < 10 or drawdown > 10 or sharpe > 4.0
    if hard_fail:
        verdict = "NO_HIGH_RISK"
    elif sharpe < 0.8:
        verdict = "NO_WEAK_SIGNAL"
    elif wf_verdict == "LIKELY_OVERFIT":
        verdict = "NO_UNSTABLE"
    elif (sharpe >= 1.2 and drawdown <= 3.0 and total_trades >= 20
          and not issues and wf_verdict in ("TRUSTWORTHY", "NOT_RUN")):
        verdict = "STRONG_YES"
    else:
        verdict = "WEAK_YES"

    log.info("-" * 60)
    log.info("get_recommendation COMPLETE (mechanical fallback)")
    log.info("  Verdict      : %s", verdict)
    log.info("  IS Sharpe    : %.4f", sharpe)
    log.info("  OOS Sharpe   : %s", f"{oos_sharpe:.4f}" if oos_sharpe else "N/A")
    log.info("  Overfit Gap  : %s", f"{overfit_gap:.4f}" if overfit_gap else "N/A")
    log.info("  Max Drawdown : %.2f%%", drawdown)
    if issues:
        for issue in issues:
            log.info("    - %s", issue)
    log.info("-" * 60)

    return {
        "status":                        "success",
        "reasoning_source":              "mechanical_fallback",
        "verdict":                       verdict,
        "issues":                        issues,
        "metrics": {
            "in_sample_sharpe": sharpe,
            "oos_sharpe":       oos_sharpe,
            "overfit_gap":      overfit_gap,
            "max_drawdown_pct": drawdown,
            "cagr_pct":         cagr,
            "win_rate_pct":     win_rate,
            "total_trades":     total_trades,
        },
        "walk_forward_verdict":          wf_verdict,
        "best_params":                   summary.get("best_strategy_params"),
        "recommended_position_size_pct": (
            0.10 if verdict == "STRONG_YES" else
            0.05 if verdict == "WEAK_YES"   else 0.0
        ),
        "strategy_spec_path":   str(out_dir / "strategy_spec.json"),
        "backtest_report_path": str(out_dir / "backtest_report.json"),
    }


# ---------------------------------------------------------------------------
# Tool 4: run_strategy_loop
# ---------------------------------------------------------------------------

# Signal formula registry — same as research/mcp_server.py so the strategy
# server can compute any signal column on-the-fly without calling research.
_FORMULA_REGISTRY: dict[str, str] = {
    "momentum_5d":   "df['momentum_5d'] = df.groupby('symbol')['close'].pct_change(5)",
    "momentum_10d":  "df['momentum_10d'] = df.groupby('symbol')['close'].pct_change(10)",
    "momentum_20d":  "df['momentum_20d'] = df.groupby('symbol')['close'].pct_change(20)",
    "returns":       "df['returns'] = df.groupby('symbol')['close'].pct_change()",
    "volatility":    "df['volatility'] = df.groupby('symbol')['close'].transform(lambda x: x.pct_change().rolling(5).std())",
    "realized_vol":  "df['realized_vol'] = df.groupby('symbol')['close'].transform(lambda x: x.pct_change().rolling(10).std())",
    "rsi_14":        (
        "_delta = df.groupby('symbol')['close'].transform(lambda x: x.diff());"
        "_gain = _delta.clip(lower=0).rolling(14).mean();"
        "_loss = (-_delta.clip(upper=0)).rolling(14).mean();"
        "df['rsi_14'] = 100 - (100 / (1 + _gain / (_loss + 1e-9)))"
    ),
    "macd": (
        "_ema12 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=12).mean());"
        "_ema26 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=26).mean());"
        "df['macd'] = _ema12 - _ema26"
    ),
}

# Signal cycling order — tried in sequence when the current signal is rejected
_SIGNAL_CYCLE = [
    "momentum_5d", "momentum_10d", "rsi_14", "macd", "volatility", "returns",
]

# Default thresholds per signal type (entry, exit lists) — for DAILY bars
_SIGNAL_THRESHOLDS: dict[str, dict] = {
    "momentum_5d":  {"entry": [0.005, 0.01, 0.02, 0.03], "exit": [0.0, 0.005, 0.01]},
    "momentum_10d": {"entry": [0.01, 0.02, 0.03, 0.05],  "exit": [0.0, 0.005, 0.01]},
    "rsi_14":       {"entry": [55, 60, 65, 70],           "exit": [40, 45, 50]},
    "macd":         {"entry": [0.0, 0.5, 1.0, 2.0],       "exit": [-1.0, -0.5, 0.0]},
    "volatility":   {"entry": [0.003, 0.005, 0.008, 0.01], "exit": [0.001, 0.002, 0.003]},
    "returns":      {"entry": [0.002, 0.005, 0.01, 0.015], "exit": [-0.005, 0.0, 0.002]},
}

# Scaled thresholds for 1-MINUTE intraday bars (WFC moves ~0.01-0.05% per bar)
# Entry/exit magnitudes are ~10x smaller than daily equivalents
_SIGNAL_THRESHOLDS_1MIN: dict[str, dict] = {
    "momentum_5d":  {"entry": [0.0003, 0.0005, 0.001, 0.002], "exit": [0.0, 0.0002, 0.0005]},
    "momentum_10d": {"entry": [0.0005, 0.001, 0.002, 0.003],  "exit": [0.0, 0.0003, 0.001]},
    "rsi_14":       {"entry": [55, 60, 65, 70],                "exit": [30, 40, 45]},
    "macd":         {"entry": [0.0, 0.01, 0.02, 0.05],         "exit": [-0.05, -0.01, 0.0]},
    "volatility":   {"entry": [0.0001, 0.0003, 0.0005, 0.001], "exit": [0.00005, 0.0001, 0.0002]},
    "returns":      {"entry": [0.0001, 0.0003, 0.0005, 0.001], "exit": [-0.0005, 0.0, 0.0001]},
}

def _get_signal_thresholds(signal_column: str, is_intraday: bool = False) -> dict:
    """Return appropriate entry/exit thresholds for a signal, scaled for bar resolution."""
    table = _SIGNAL_THRESHOLDS_1MIN if is_intraday else _SIGNAL_THRESHOLDS
    return table.get(signal_column, table.get("momentum_5d", {"entry": [0.005, 0.01, 0.02], "exit": [0.0, 0.005]}))


def _resample_intraday_to_daily(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """
    Resample intraday OHLCV bars to daily OHLCV bars.

    Groups by symbol (if present) + calendar date. Returns a clean daily
    DataFrame with the same columns as the input (open/high/low/close/volume).
    """
    df2 = df.copy()
    df2["_dt"]   = pd.to_datetime(df2[date_col])
    df2["_date"] = df2["_dt"].dt.date

    agg_dict: dict = {}
    for col in ("open", "high", "low", "close"):
        if col in df2.columns:
            agg_dict[col] = {"open": "first", "high": "max", "low": "min", "close": "last"}[col]
    if "volume" in df2.columns:
        agg_dict["volume"] = "sum"

    if "symbol" in df2.columns:
        groups = []
        for sym, g in df2.groupby("symbol"):
            daily = g.groupby("_date").agg(agg_dict).reset_index()
            daily["symbol"] = sym
            daily = daily.rename(columns={"_date": date_col})
            daily[date_col] = pd.to_datetime(daily[date_col])
            groups.append(daily)
        result = pd.concat(groups, ignore_index=True)
    else:
        result = df2.groupby("_date").agg(agg_dict).reset_index()
        result = result.rename(columns={"_date": date_col})
        result[date_col] = pd.to_datetime(result[date_col])

    return result.sort_values(date_col).reset_index(drop=True)

# Prompt sent to NCSA when the local formula registry is exhausted and we need
# the LLM to invent a brand-new signal from scratch.
_SIGNAL_DESIGN_PROMPT = """\
You are a quantitative analyst designing a new trading signal for a momentum strategy backtest.

Context:
- Asset class: equities (daily OHLCV bars)
- Available DataFrame columns: {available_columns}
- Signals already tried (MUST NOT reuse these exact names): {tried_signals}
- Recent failure summary: {failure_summary}
- Out-of-sample regime distribution (from walk-forward windows): {regime_distribution}

Design ONE new signal column that avoids the weaknesses of the failed signals.
The signal must be computable purely from the available columns using pandas/numpy.

Return ONLY valid JSON — no markdown fences, no explanation:
{{
  "signal_column": "new_column_name",
  "formula": "df['new_column_name'] = <pandas/numpy expression>",
  "entry_threshold_values": [<3-5 floats, ascending>],
  "exit_threshold_values": [<2-4 floats, all less than smallest entry>],
  "holding_period_values": [5, 10, 20],
  "rationale": "<one sentence explaining the choice>"
}}

Rules:
- signal_column must be a valid Python identifier NOT present in the tried list
- formula is one Python statement (or multiple semicolon-separated statements)
- Use df.groupby('symbol')['close'].transform(...) for multi-stock safety
- entry_threshold_values must ALL be strictly greater than exit_threshold_values
- If momentum signals failed due to ADVERSE/CHOPPY regimes, consider:
    * Mean-reversion: negative short-term momentum (e.g. contrarian_5d)
    * Volatility-normalised momentum: returns / rolling std
    * Volume-based: on-balance volume delta, volume-price trend
    * Relative strength vs rolling mean: (close - ma) / ma
    * Regime-aware: signal that is naturally low during sideways markets
"""


def _classify_fix(improvement_text: str, current_signal: str = "") -> str:
    """Map LLM improvement suggestion to an action type."""
    # Oscillators (RSI, MACD) are already regime-aware — applying a moving-average
    # regime filter on top of them rarely helps and wastes an iteration.
    _OSCILLATORS = {"rsi_14", "macd"}
    if any(current_signal.startswith(o) for o in _OSCILLATORS):
        return "new_signal"
    t = improvement_text.lower()
    if any(w in t for w in ("regime", "filter", "trend", "adverse", "condition")):
        return "regime_filter"
    if any(w in t for w in ("signal", "indicator", "different", "alternative", "rsi", "macd")):
        return "new_signal"
    return "regime_filter"   # safe default


def _apply_regime_filter(df: pd.DataFrame, sp: SignalPackage) -> tuple:
    """
    Gate the existing signal with a 20-day MA regime filter.

    Instead of zeroing the signal (too aggressive), we replace the signal with
    NaN during non-trending periods so the backtest template naturally skips
    entries — positions already open are not affected (held to exit threshold).
    Returns (new_df, new_signal_package).
    """
    df = df.copy()
    sp = copy.copy(sp)
    original_col = sp.signal_column
    filtered_col = f"{original_col}_regime_filtered"

    ma     = df.groupby("symbol")["close"].transform(
        lambda x: x.rolling(20, min_periods=1).mean()
    )
    regime = df["close"] > ma          # True = TRENDING, False = ADVERSE
    # NaN in adverse periods → no new entry signal; existing position unaffected
    df[filtered_col] = df[original_col].where(regime, other=float("nan"))

    sp.signal_column  = filtered_col
    sp.signal_formula = (
        f"_ma = df.groupby('symbol')['close'].transform(lambda x: x.rolling(20, min_periods=1).mean());"
        f"_regime = df['close'] > _ma;"
        f"df['{filtered_col}'] = df['{original_col}'].where(_regime, other=float('nan'))"
    )
    log.info(
        "Regime filter applied: '%s' masked to NaN in ADVERSE periods → '%s'",
        original_col, filtered_col,
    )
    return df, sp


def _try_new_signal(df: pd.DataFrame, tried: set, is_intraday: bool = False) -> tuple:
    """
    Pick the next untried signal from _SIGNAL_CYCLE, compute it, return
    (new_df, new_signal_package).  Returns (None, None) if all are exhausted.

    Args:
        is_intraday: If True, use intraday-scaled thresholds and shorter holding periods.
    """
    df = df.copy()
    holding_periods = [3, 5, 10] if is_intraday else [5, 10, 20]
    for col in _SIGNAL_CYCLE:
        if col in tried:
            continue
        formula = _FORMULA_REGISTRY.get(col)
        if formula is None:
            continue
        try:
            exec_ns = {"df": df, "pd": pd, "np": np}   # shared namespace across statements
            for stmt in formula.split(";"):
                stmt = stmt.strip()
                if stmt:
                    exec(stmt, exec_ns)  # noqa: S102
            if col not in df.columns:
                continue
            thresh = _get_signal_thresholds(col, is_intraday=is_intraday)
            sp = SignalPackage(
                signal_column          = col,
                signal_formula         = formula,
                entry_threshold_values = thresh["entry"],
                exit_threshold_values  = thresh["exit"],
                holding_period_values  = holding_periods,
                stop_loss_values       = [0.03, 0.05, None],
                take_profit_values     = [0.07, 0.10, None],
            )
            log.info("New signal selected: %s  (is_intraday=%s)", col, is_intraday)
            return df, sp
        except Exception as exc:
            log.warning("Could not compute signal '%s': %s", col, exc)
    return None, None


def _ask_llm_for_new_signal(
    tried_signals: set,
    failure_summary: str,
    regime_distribution: dict,
    df: pd.DataFrame,
) -> tuple:
    """
    Ask the NCSA LLM to design a brand-new signal + Python formula when the
    local formula registry is exhausted.

    The LLM receives the failure context (which signals were tried, why they
    failed, how the out-of-sample windows looked) and returns a new signal
    column name, a pandas formula, and parameter suggestions.

    Returns (new_df, signal_package) on success, (None, None) on failure.
    Must be called from a background thread — the NCSA call blocks for ~30 s.
    """
    if not _HAS_NCSA:
        log.warning("LOOP: no NCSA key — cannot ask LLM to design new signal")
        return None, None

    available_cols = sorted(c for c in df.columns if c != "index")
    prompt = _SIGNAL_DESIGN_PROMPT.format(
        available_columns   = ", ".join(available_cols),
        tried_signals       = ", ".join(sorted(tried_signals)),
        failure_summary     = failure_summary or "strategy failed quality thresholds",
        regime_distribution = json.dumps(regime_distribution),
    )

    log.info("LOOP: calling NCSA (%s) to design new signal …", _NCSA_MODEL)
    try:
        raw = _call_ncsa_recommendation(
            "You are a quantitative finance expert. Return only valid JSON when asked — "
            "no markdown fences, no preamble.",
            prompt,
        )
    except Exception as exc:
        log.warning("LOOP: NCSA signal design call failed: %s", exc)
        return None, None

    # ── Parse the response ────────────────────────────────────────────────
    try:
        if "<think>" in raw:
            end = raw.rfind("</think>")
            if end != -1:
                raw = raw[end + len("</think>"):].strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            raw = raw[s:e + 1]
        parsed = json.loads(raw)
    except Exception as exc:
        log.warning("LOOP: LLM signal design JSON parse failed: %s  raw=%.200s", exc, raw)
        return None, None

    new_col   = parsed.get("signal_column", "").strip()
    formula   = parsed.get("formula", "").strip()
    entry     = parsed.get("entry_threshold_values", [0.01, 0.02, 0.03])
    exit_t    = parsed.get("exit_threshold_values",  [0.0, 0.005])
    holding   = parsed.get("holding_period_values",  [5, 10, 20])
    rationale = parsed.get("rationale", "")

    if not new_col or not formula:
        log.warning("LOOP: LLM signal design missing 'signal_column' or 'formula'")
        return None, None

    if new_col in tried_signals:
        log.warning("LOOP: LLM suggested already-tried signal '%s' — skipping", new_col)
        return None, None

    # ── Execute the formula into a copy of the DataFrame ─────────────────
    df_new = df.copy()
    try:
        exec_ns = {"df": df_new, "pd": pd, "np": np}  # shared namespace across statements
        for stmt in formula.split(";"):
            stmt = stmt.strip()
            if stmt:
                exec(stmt, exec_ns)  # noqa: S102
        if new_col not in df_new.columns:
            log.warning("LOOP: LLM formula executed but column '%s' not created — skipping", new_col)
            return None, None
    except Exception as exc:
        log.warning("LOOP: LLM formula exec failed: %s  formula: %.300s", exc, formula)
        return None, None

    sp = SignalPackage(
        signal_column          = new_col,
        signal_formula         = formula,
        entry_threshold_values = entry,
        exit_threshold_values  = exit_t,
        holding_period_values  = holding,
        stop_loss_values       = [0.03, 0.05, None],
        take_profit_values     = [0.07, 0.10, None],
    )
    log.info("LOOP: LLM designed new signal '%s'  rationale: %s", new_col, rationale)
    return df_new, sp


def _run_iteration(
    df: pd.DataFrame,
    signal_package: SignalPackage,
    constraints: "Constraints",
    out_dir: Path,
    mandate: str,
    signal_description: str,
    asset_class: str,
    train_window_days: int = 180,
    test_window_days: int = 60,
    iteration_history: list | None = None,
) -> dict:
    """
    Run backtest + walk-forward + LLM recommendation for one iteration.
    Saves results to out_dir and returns a structured result dict.
    """
    # --- save modified df to a temp parquet so agent.run() can load it ---
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name
    df.to_parquet(tmp_path, index=False)

    dataset_config = DatasetConfig(file_path=tmp_path)

    # --- backtest ---
    agent = StrategyBuilderAgent(
        template_name       = "threshold_momentum",
        verbose             = False,
        mandate             = mandate,
        use_llm_search_space= True,
        signal_description  = signal_description,
        asset_class         = asset_class,
    )
    spec, report, summary = agent.run(
        signal_package = signal_package,
        dataset_config = dataset_config,
        constraints    = constraints,
        output_dir     = str(out_dir),
    )
    is_sharpe = summary.best_metrics.get("sharpe_ratio", 0)

    # --- detect intraday data and configure walk-forward windows accordingly ---
    _date_col = dataset_config.date_column
    _dates    = pd.to_datetime(df[_date_col]) if _date_col in df.columns else None
    _is_intraday = False
    _use_bar_wf  = False
    _wf_train    = train_window_days
    _wf_test     = test_window_days
    if _dates is not None and len(_dates) > 1:
        _bar_interval_min = (_dates.sort_values().diff().dropna().median().total_seconds() / 60)
        _is_intraday = _bar_interval_min < 60 * 24  # less than a full day per bar
        if _is_intraday:
            # Use bar-based walk-forward windows sized to the dataset
            # Target ~6-9 test windows; minimum 30 bars per test, 100 bars train
            _n_bars   = len(df)
            _wf_test  = max(30, _n_bars // 10)
            _wf_train = max(100, _wf_test * 3)
            _use_bar_wf = True
            log.info(
                "Intraday dataset detected (bar_interval=%.1f min). "
                "Using bar-based walk-forward: train=%d bars, test=%d bars, total=%d bars.",
                _bar_interval_min, _wf_train, _wf_test, _n_bars,
            )

    # --- walk-forward ---
    template  = get_template("threshold_momentum")
    wf        = walk_forward_evaluate(
        df, template, signal_package, constraints, dataset_config,
        _wf_train, _wf_test,
        use_bar_windows=_use_bar_wf,
    )
    wf_agg    = wf.get("aggregate", {})
    oos_sharpe   = wf_agg.get("stitched_oos_sharpe", 0)
    overfit_gap  = wf_agg.get("overfit_gap", 999)
    wf_verdict   = wf_agg.get("trust_verdict", "UNKNOWN")

    # write walk-forward report so _build_analysis can read it
    wf_report_path = out_dir / "walk_forward_report.json"
    wf_report_path.write_text(json.dumps(wf, indent=2, default=str))

    # --- LLM recommendation ---
    analysis        = _build_analysis(out_dir)
    regime_dist     = analysis.get("patterns", {}).get("regime_distribution", {})

    # Build a compact history string so the LLM knows what has already been tried
    history_lines = []
    if iteration_history:
        for h in iteration_history:
            if "error" in h:
                history_lines.append(
                    f"  iter {h.get('iteration','?')}: {h.get('signal_column', h.get('fix_applied','?'))} "
                    f"→ ERROR ({h['error'][:60]})"
                )
            else:
                history_lines.append(
                    f"  iter {h.get('iteration','?')}: {h.get('signal_column','?')} "
                    f"OOS={h.get('oos_sharpe','?'):.3f}  gap={h.get('overfit_gap','?'):.2f}  "
                    f"verdict={h.get('verdict','?')}"
                )
    history_str = "\n".join(history_lines) if history_lines else "  (first iteration)"

    # Determine which signal families have been tried
    tried_families = set()
    if iteration_history:
        for h in iteration_history:
            col = h.get("signal_column", "")
            for fam in ("momentum", "rsi", "macd", "volatility", "returns"):
                if fam in col:
                    tried_families.add(fam)
    all_standard_tried = tried_families.issuperset({"momentum", "rsi", "macd"})

    user_message = (
        "Here is the strategy analysis data. Reason over it using your instructions "
        "and return your verdict as a JSON object with exactly these fields:\n\n"
        "{\n"
        '  "verdict": "one of: STRONG_YES, WEAK_YES, NO_UNSTABLE, NO_WEAK_SIGNAL, NO_HIGH_RISK",\n'
        '  "one_line_reason": "the single biggest factor driving this verdict",\n'
        '  "evidence": ["bullet 1", "bullet 2", "bullet 3"],\n'
        '  "most_important_improvement": "one specific actionable change",\n'
        '  "recommended_position_size_pct": 0.0,\n'
        '  "next_action": {\n'
        '    "type": "one of: regime_filter | new_signal | llm_signal_design | none",\n'
        '    "reason": "why this action addresses the main failure mode"\n'
        '  }\n'
        "}\n\n"
        "Guidelines for next_action — READ THE HISTORY CAREFULLY before deciding:\n"
        '- Use "regime_filter" ONLY if: (a) current signal is a pure momentum/trend signal '
        "(not RSI or MACD which are already oscillators), AND (b) the signal has NOT already "
        "been regime-filtered in a previous iteration (check the history).\n"
        '- Use "new_signal" to try a different signal from the standard library '
        "(momentum_10d, rsi_14, macd, etc.) if regime_filter was already tried for this signal.\n"
        '- Use "llm_signal_design" when momentum signals (5d and 10d), RSI, and MACD have ALL '
        "been tried and failed — this triggers the LLM to invent a completely new signal formula.\n"
        '- Use "none" when verdict is STRONG_YES or WEAK_YES.\n\n'
        f"{'⚠️  All standard signals (momentum, RSI, MACD) have been tried — use llm_signal_design.' if all_standard_tried else ''}\n"
        f"Current signal: {signal_package.signal_column}\n\n"
        f"Iteration history (what has already been tried):\n{history_str}\n\n"
        f"Strategy analysis:\n{json.dumps(analysis, indent=2, default=str)}"
    )

    verdict      = "NO_UNSTABLE"
    improvement  = ""
    position_pct = 0.0
    evidence     = []
    next_action  = {"type": "new_signal", "reason": "default fallback"}
    try:
        raw = _call_ncsa_recommendation(_ORCHESTRATOR_PROMPT, user_message)
        if "<think>" in raw:
            end = raw.rfind("</think>")
            if end != -1:
                raw = raw[end + len("</think>"):].strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            raw = raw[s:e + 1]
        llm = json.loads(raw)
        verdict      = llm.get("verdict", verdict)
        improvement  = llm.get("most_important_improvement", "")
        position_pct = llm.get("recommended_position_size_pct", 0.0)
        evidence     = llm.get("evidence", [])
        next_action  = llm.get("next_action", next_action)
        log.info("  LLM next_action: %s — %s",
                 next_action.get("type"), next_action.get("reason", "")[:80])
    except Exception as exc:
        log.warning("LLM recommendation failed in loop: %s", exc)

    # clean up temp file
    try:
        Path(tmp_path).unlink()
    except OSError:
        pass

    return {
        "signal_column":              signal_package.signal_column,
        "backtest_sharpe":            round(is_sharpe, 4),
        "oos_sharpe":                 round(oos_sharpe, 4),
        "overfit_gap":                round(overfit_gap, 4),
        "walk_forward_verdict":       wf_verdict,
        "verdict":                    verdict,
        "evidence":                   evidence,
        "improvement":                improvement,
        "next_action":                next_action,
        "regime_distribution":        regime_dist,
        "recommended_position_size_pct": position_pct,
        "best_params":                summary.best_strategy_params,
    }


# Shared state for the background loop
_LOOP_STATE: dict = {"status": "idle", "result": None}
_LOOP_RESULT_PATH = _DEFAULT_OUTPUT_DIR / "loop_result.json"


def _run_loop_background(
    dataset_path: str,
    signal_path: str,
    signal_description: str,
    asset_class: str,
    mandate: str,
    max_iterations: int,
    output_dir: str,
) -> None:
    """Inner function — runs in a daemon thread."""
    _LOOP_STATE["status"] = "running"
    _LOOP_STATE["result"] = None
    try:
        result = _strategy_loop_core(
            dataset_path, signal_path, signal_description,
            asset_class, mandate, max_iterations, output_dir,
        )
        _LOOP_STATE["result"] = result
        _LOOP_STATE["status"] = "done"
        try:
            out = Path(output_dir or str(_DEFAULT_OUTPUT_DIR))
            out.mkdir(parents=True, exist_ok=True)
            (out / "loop_result.json").write_text(json.dumps(result, indent=2, default=str))
            log.info("LOOP: result written to loop_result.json")
        except Exception as write_exc:
            log.warning("LOOP: could not write loop_result.json: %s", write_exc)
    except Exception as exc:
        _LOOP_STATE["status"] = "error"
        _LOOP_STATE["result"] = {"error": str(exc)}
        log.error("LOOP background thread failed: %s", exc)


@mcp.tool()
def run_strategy_loop(
    dataset_path: str = "",
    signal_path: str = "",
    signal_description: str = "5-day price momentum",
    asset_class: str = "equities",
    mandate: str = "",
    max_iterations: int = 8,
    output_dir: str = "",
) -> dict:
    """
    Autonomous strategy refinement loop — runs in the background and returns immediately.

    Runs backtest → walk-forward → LLM recommendation. If the verdict is NO,
    automatically applies the suggested fix and retries:

    Fix priority order:
      1. Regime filter (mask signal to NaN in adverse market periods)
      2. Next signal from formula registry (momentum_10d, rsi_14, macd, …)
      3. LLM-designed signal — NCSA invents a brand-new formula from scratch

    Stops early when:
      - A YES verdict is received, or
      - OOS Sharpe did not improve for 2 consecutive iterations (stagnation), or
      - max_iterations is reached.

    Call get_loop_result after ~3-8 minutes to retrieve the outcome.
    On a YES verdict, strategy_spec.json is ready for the execution agent.

    Args:
        dataset_path:       Path to .parquet dataset (ingestion agent output).
        signal_path:        Path to signal_package.json (research agent output).
        signal_description: Plain-English description of the signal.
        asset_class:        Asset class context (e.g. "equities").
        mandate:            Investment objective (e.g. "minimize drawdown").
        max_iterations:     Max refinement attempts (default 6).
        output_dir:         Where to write output JSON files.
    """
    log.info("=" * 60)
    log.info("TOOL: run_strategy_loop  max_iterations=%d  (background)", max_iterations)
    log.info("=" * 60)

    _LOOP_STATE["status"] = "starting"
    thread = threading.Thread(
        target=_run_loop_background,
        args=(dataset_path, signal_path, signal_description,
              asset_class, mandate, max_iterations, output_dir),
        daemon=True,
        name="strategy_loop",
    )
    thread.start()

    return {
        "status":  "started",
        "message": (
            f"Strategy loop launched in background (up to {max_iterations} iterations). "
            "Fix sequence: regime filter → formula registry (momentum/RSI/MACD/…) → LLM-designed signal. "
            "Stops early on YES verdict or 2-iteration stagnation. "
            "Expected duration: 3–15 minutes depending on how many iterations are needed. "
            "Call get_loop_result to check progress and retrieve the final verdict."
        ),
        "result_path": str(Path(output_dir or _DEFAULT_OUTPUT_DIR) / "loop_result.json"),
    }


@mcp.tool()
def get_loop_result() -> dict:
    """
    Check the status of the background strategy loop and retrieve the result.

    Returns the current status (running / done / error) and, when done,
    the full result including iteration history and final verdict.
    Call this after run_strategy_loop — poll every 60s until status is 'done'.
    """
    status = _LOOP_STATE.get("status", "idle")
    result = _LOOP_STATE.get("result")

    if status == "idle":
        # Try reading from disk in case server restarted
        if _LOOP_RESULT_PATH.exists():
            try:
                result = json.loads(_LOOP_RESULT_PATH.read_text())
                return {"status": "done", **result}
            except Exception:
                pass
        return {"status": "idle", "message": "No loop has been started yet."}

    if status == "running":
        return {"status": "running", "message": "Loop is still running — try again in 60 seconds."}

    if status == "error":
        return {"status": "error", "error": result.get("error") if result else "unknown"}

    # done
    return {"status": "done", **(result or {})}


def _strategy_loop_core(
    dataset_path: str,
    signal_path: str,
    signal_description: str,
    asset_class: str,
    mandate: str,
    max_iterations: int,
    output_dir: str,
) -> dict:
    """Core loop logic — called from background thread."""
    log.info("=" * 60)
    log.info("LOOP CORE: max_iterations=%d", max_iterations)
    log.info("=" * 60)

    out_dir     = Path(output_dir or _DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    constraints = Constraints.from_json(str(_DEFAULT_CONSTRAINTS))

    # --- load initial signal package and dataset ---
    # Prefer the research agent's output (has signal_formula) over the bare examples default
    _RESEARCH_SIGNAL = Path(_DEFAULT_SIGNAL).parent.parent / "research" / "outputs" / "signal_package.json"
    if not signal_path:
        if _RESEARCH_SIGNAL.exists():
            signal_path = str(_RESEARCH_SIGNAL)
            log.info("LOOP: using research signal package: %s", signal_path)
        else:
            signal_path = str(_DEFAULT_SIGNAL)

    sp = SignalPackage.from_json(signal_path)

    # Back-fill signal_formula from registry if missing (e.g. old examples/signal_package.json)
    if sp.signal_formula is None and sp.signal_column in _FORMULA_REGISTRY:
        sp.signal_formula = _FORMULA_REGISTRY[sp.signal_column]
        log.info("LOOP: back-filled signal_formula for '%s' from registry", sp.signal_column)

    ds_path = dataset_path or str(_DEFAULT_PARQUET)
    df = load_dataset(
        DatasetConfig(file_path=ds_path),
        required_columns=[sp.signal_column],
        signal_formula=sp.signal_formula,
    )

    # ── Data quality guard ────────────────────────────────────────────────
    # Rolling signals (momentum, RSI …) need many bars; 1 day of tick data is useless.
    MIN_BARS = 60
    if len(df) < MIN_BARS:
        log.warning(
            "LOOP: real dataset has only %d bars (need >= %d). "
            "Falling back to sample_data.parquet for backtesting.",
            len(df), MIN_BARS,
        )
        ds_path = str(_DEFAULT_PARQUET)
        df = load_dataset(
            DatasetConfig(file_path=ds_path),
            required_columns=[sp.signal_column],
            signal_formula=sp.signal_formula,
        )
        log.info("LOOP: sample_data loaded — %d bars", len(df))

    # ── Detect intraday resolution ─────────────────────────────────────────
    _dc = DatasetConfig(file_path=ds_path).date_column
    _is_intraday = False
    _original_is_intraday = False   # remember for exit-threshold scaling later
    if _dc in df.columns and len(df) > 1:
        _ts = pd.to_datetime(df[_dc]).sort_values()
        _med_gap_min = _ts.diff().dropna().median().total_seconds() / 60
        _is_intraday = _med_gap_min < 60 * 24  # sub-daily bars
        if _is_intraday:
            _original_is_intraday = True
            log.info(
                "LOOP: intraday data detected (median bar gap=%.1f min). "
                "Resampling to daily OHLCV for strategy validation.",
                _med_gap_min,
            )
            # Strategy backtesting needs daily-scale returns and enough distinct
            # "trading days" to pass quality filters. Resample intraday → daily.
            try:
                df_daily = _resample_intraday_to_daily(df, _dc)
                n_daily  = len(df_daily)
                log.info("LOOP: resampled to %d daily bars", n_daily)

                if n_daily >= MIN_BARS:
                    # Enough daily bars — use resampled data for backtesting
                    df          = df_daily
                    _is_intraday = False
                    log.info("LOOP: using resampled daily data (%d bars) for strategy validation", n_daily)
                else:
                    # Too few trading days — fall back to sample_data.parquet
                    log.info(
                        "LOOP: only %d daily bars after resample (need >= %d) — "
                        "falling back to sample_data.parquet for strategy validation.",
                        n_daily, MIN_BARS,
                    )
                    ds_path_bt = str(_DEFAULT_PARQUET)
                    df = load_dataset(
                        DatasetConfig(file_path=ds_path_bt),
                        required_columns=[sp.signal_column],
                        signal_formula=sp.signal_formula,
                    )
                    _is_intraday = False
                    log.info("LOOP: sample_data loaded for backtesting — %d bars", len(df))

            except Exception as resample_exc:
                log.warning("LOOP: resample to daily failed (%s) — keeping intraday bars", resample_exc)
                # Fall through to intraday-scaled thresholds as before

            if not _is_intraday:
                # Switched to daily data — reset thresholds to daily scale
                _thresh = _get_signal_thresholds(sp.signal_column, is_intraday=False)
                sp = SignalPackage(
                    signal_column          = sp.signal_column,
                    signal_formula         = sp.signal_formula,
                    entry_threshold_values = _thresh["entry"],
                    exit_threshold_values  = _thresh["exit"],
                    holding_period_values  = [5, 10, 20],
                    stop_loss_values       = sp.stop_loss_values,
                    take_profit_values     = sp.take_profit_values,
                )
                log.info(
                    "LOOP: signal package reset to daily scale: entry=%s exit=%s",
                    _thresh["entry"], _thresh["exit"],
                )
            else:
                # Still intraday (resample failed) — use intraday-scaled thresholds
                _thresh = _get_signal_thresholds(sp.signal_column, is_intraday=True)
                sp = SignalPackage(
                    signal_column          = sp.signal_column,
                    signal_formula         = sp.signal_formula,
                    entry_threshold_values = _thresh["entry"],
                    exit_threshold_values  = _thresh["exit"],
                    holding_period_values  = [3, 5, 10],
                    stop_loss_values       = sp.stop_loss_values,
                    take_profit_values     = sp.take_profit_values,
                )
                log.info("LOOP: initial signal package rescaled for intraday: entry=%s exit=%s",
                         _thresh["entry"], _thresh["exit"])

    tried_signals   = {sp.signal_column}
    history         = []
    best_result     = None
    best_oos        = -999
    stagnation_count = 0   # consecutive iterations without OOS improvement

    for i in range(1, max_iterations + 1):
        fix_label = "none" if i == 1 else history[-1].get("_next_fix", "unknown")
        log.info("-" * 60)
        log.info("LOOP iteration %d/%d  signal=%s  fix=%s",
                 i, max_iterations, sp.signal_column, fix_label)

        try:
            result = _run_iteration(
                df, sp, constraints, out_dir,
                mandate, signal_description, asset_class,
                iteration_history=history,
            )
        except Exception as exc:
            log.warning("Iteration %d failed: %s", i, exc)
            history.append({"iteration": i, "fix_applied": fix_label,
                            "error": str(exc)})
            # try next registry signal first
            df2, sp2 = _try_new_signal(df, tried_signals, is_intraday=_is_intraday)
            if df2 is not None:
                df, sp = df2, sp2
                tried_signals.add(sp.signal_column)
                history[-1]["_next_fix"] = f"new_signal_{sp.signal_column}"
            else:
                # Registry exhausted — ask LLM to design something new
                log.info("LOOP: registry exhausted after error — asking LLM to design signal")
                df2, sp2 = _ask_llm_for_new_signal(
                    tried_signals       = tried_signals,
                    failure_summary     = str(exc),
                    regime_distribution = {},
                    df                  = df,
                )
                if df2 is not None:
                    df, sp = df2, sp2
                    tried_signals.add(sp.signal_column)
                    history[-1]["_next_fix"] = f"llm_designed_{sp.signal_column}"
                else:
                    history[-1]["_next_fix"] = "exhausted"
                    log.info("LOOP: all options exhausted after error — stopping")
                    break
            continue

        result["iteration"]  = i
        result["fix_applied"] = fix_label

        # Track best OOS Sharpe and detect stagnation
        if result["oos_sharpe"] > best_oos:
            best_oos         = result["oos_sharpe"]
            best_result      = result
            stagnation_count = 0
        else:
            stagnation_count += 1

        verdict = result["verdict"]
        log.info("  verdict=%s  oos_sharpe=%.4f  stagnation=%d",
                 verdict, result["oos_sharpe"], stagnation_count)

        # YES → done
        if verdict in ("STRONG_YES", "WEAK_YES"):
            result["_next_fix"] = "none (accepted)"
            history.append(result)
            log.info("LOOP: accepted on iteration %d", i)
            break

        # Stagnation guard: stop if OOS has not improved for 2 consecutive iterations
        # (only enforce after iteration 2 so the very first NO always gets one fix attempt)
        if stagnation_count >= 2 and i >= 2:
            result["_next_fix"] = "stagnation_stop"
            history.append(result)
            log.info("LOOP: OOS Sharpe did not improve for 2 consecutive iterations — stopping")
            break

        # NO → use the LLM's next_action to decide what to try
        if i < max_iterations:
            next_action   = result.get("next_action", {})
            action_type   = next_action.get("type", "new_signal")
            action_reason = next_action.get("reason", "")
            log.info("  LLM action: %s — %s", action_type, action_reason[:80])

            regime_candidate = f"{sp.signal_column}_regime_filtered"
            already_filtered = sp.signal_column.endswith("_regime_filtered")
            regime_not_tried = regime_candidate not in tried_signals

            if action_type == "regime_filter" and regime_not_tried and not already_filtered:
                df, sp = _apply_regime_filter(df, sp)
                tried_signals.add(sp.signal_column)
                result["_next_fix"] = f"regime_filter → {sp.signal_column}"

            elif action_type == "llm_signal_design":
                # LLM explicitly asked for a brand-new signal
                log.info("LOOP: LLM requested signal design — asking NCSA")
                df2, sp2 = _ask_llm_for_new_signal(
                    tried_signals       = tried_signals,
                    failure_summary     = result.get("improvement", action_reason),
                    regime_distribution = result.get("regime_distribution", {}),
                    df                  = df,
                )
                if df2 is not None:
                    df, sp = df2, sp2
                    tried_signals.add(sp.signal_column)
                    result["_next_fix"] = f"llm_designed_{sp.signal_column}"
                else:
                    result["_next_fix"] = "exhausted"
                    history.append(result)
                    log.info("LOOP: LLM signal design failed — stopping")
                    break

            else:
                # "new_signal" or regime not applicable — try next registry signal
                df2, sp2 = _try_new_signal(df, tried_signals, is_intraday=_is_intraday)
                if df2 is not None:
                    df, sp = df2, sp2
                    tried_signals.add(sp.signal_column)
                    result["_next_fix"] = f"new_signal_{sp.signal_column}"
                else:
                    # Registry exhausted → ask LLM to design a brand-new signal
                    log.info("LOOP: registry exhausted — asking LLM to design new signal")
                    df2, sp2 = _ask_llm_for_new_signal(
                        tried_signals       = tried_signals,
                        failure_summary     = result.get("improvement", "all registry signals tried"),
                        regime_distribution = result.get("regime_distribution", {}),
                        df                  = df,
                    )
                    if df2 is not None:
                        df, sp = df2, sp2
                        tried_signals.add(sp.signal_column)
                        result["_next_fix"] = f"llm_designed_{sp.signal_column}"
                    else:
                        result["_next_fix"] = "exhausted"
                        history.append(result)
                        log.info("LOOP: all options exhausted (registry + LLM) — stopping")
                        break
        else:
            result["_next_fix"] = "max_iterations_reached"

        history.append(result)

    # --- final summary ---
    final = best_result or (history[-1] if history else {})
    final_verdict = final.get("verdict", "NO_UNSTABLE")
    viable = final_verdict in ("STRONG_YES", "WEAK_YES")

    log.info("=" * 60)
    log.info("LOOP COMPLETE  iterations=%d  best_verdict=%s  best_oos=%.4f",
             len(history), final_verdict, best_oos)
    log.info("=" * 60)

    # ── Intraday exit threshold scaling ───────────────────────────────────
    # When the original dataset was intraday (1-min etc.) but backtesting ran
    # on daily-resampled / sample data, the best_params exit_threshold is
    # calibrated for daily returns (e.g. 0.01 = 1%).  The live monitor
    # computes the signal on 1-min bars where returns are ~50× smaller.
    # Store a pre-scaled threshold so the monitor can use the right scale.
    _intraday_exit_threshold = None
    if _original_is_intraday:
        _daily_exit = (final.get("best_params") or {}).get("exit_threshold")
        if _daily_exit is not None:
            # 1-min returns are roughly 1/50th of daily returns for large-cap equities
            _INTRADAY_SCALE = 1 / 50
            _intraday_exit_threshold = round(float(_daily_exit) * _INTRADAY_SCALE, 7)
            log.info(
                "LOOP: intraday_exit_threshold = %.7f  (daily=%.4f × scale=1/50)",
                _intraday_exit_threshold, _daily_exit,
            )

    return {
        "status":                    "viable_strategy_found" if viable else "no_viable_strategy",
        "total_iterations":          len(history),
        "final_verdict":             final_verdict,
        "final_signal_column":       sp.signal_column,
        "final_signal_formula":      sp.signal_formula,   # ← persisted for monitor
        "best_oos_sharpe":           round(best_oos, 4),
        "recommended_position_size_pct": final.get("recommended_position_size_pct", 0.0),
        "best_params":               final.get("best_params"),
        "intraday_exit_threshold":   _intraday_exit_threshold,  # scaled for 1-min bars
        "original_data_was_intraday": _original_is_intraday,
        "evidence":                  final.get("evidence", []),
        "improvement":               final.get("improvement", ""),
        "iteration_history":         history,
        "order_ready":               viable,
        "strategy_spec_path":        str(out_dir / "strategy_spec.json"),
        "backtest_report_path":      str(out_dir / "backtest_report.json"),
    }


# ---------------------------------------------------------------------------
# Tool 5: get_overfitting_gap
# ---------------------------------------------------------------------------

@mcp.tool()
def get_overfitting_gap(output_dir: str = "") -> dict:
    """
    Quick check: read walk_forward_report.json and return the overfit gap.

    Overfit gap = mean in-sample Sharpe minus mean OOS Sharpe.
    - Gap < 0.3  -> strategy generalises well, trustworthy
    - Gap 0.3-0.6 -> borderline, trade with reduced position size
    - Gap > 0.6  -> strategy is overfit, do not trade

    Returns an error if walk_forward has not been run yet.

    Args:
        output_dir: Directory where walk_forward_report.json was written.
    """
    wf_path = Path(output_dir or _DEFAULT_OUTPUT_DIR) / "walk_forward_report.json"

    if not wf_path.exists():
        return {
            "status":  "error",
            "message": "walk_forward_report.json not found. Run run_walk_forward first.",
        }

    wf  = json.loads(wf_path.read_text())
    agg = wf.get("aggregate", {})
    gap = agg.get("overfit_gap")

    return {
        "status":                "success",
        "overfit_gap":           gap,
        "mean_in_sample_sharpe": agg.get("mean_in_sample_sharpe"),
        "mean_oos_sharpe":       agg.get("mean_oos_sharpe"),
        "stitched_oos_sharpe":   agg.get("stitched_oos_sharpe"),
        "n_windows":             wf["config"]["n_windows"],
        "verdict": (
            "TRUSTWORTHY"    if gap is not None and gap < 0.3 else
            "BORDERLINE"     if gap is not None and gap < 0.6 else
            "LIKELY_OVERFIT" if gap is not None else
            "UNKNOWN"
        ),
    }


# ---------------------------------------------------------------------------
# Internal helper — called by get_recommendation, not exposed as a tool
# ---------------------------------------------------------------------------

def _build_analysis(out_dir: Path) -> dict:
    """
    Build the structured analysis payload used by get_recommendation.

    Reads summary.json, walk_forward_report.json, backtest_report.json and
    computes regime hints, param stability, seasonality, signal health, and
    pattern detection. Assumes all three files exist (caller must verify).
    """
    summary = json.loads((out_dir / "summary.json").read_text())
    wf      = json.loads((out_dir / "walk_forward_report.json").read_text())
    report  = json.loads((out_dir / "backtest_report.json").read_text())

    windows         = wf["windows"]
    trade_log       = report["trade_log"]
    agg             = wf["aggregate"]
    best_params     = summary["best_strategy_params"]
    overall_metrics = summary["best_metrics"]

    # -----------------------------------------------------------------------
    # 1. Per-window breakdown with regime hints
    # -----------------------------------------------------------------------
    def _regime_hint(oos_sharpe: float, oos_trades: int) -> str:
        """Infer market regime from OOS performance."""
        if oos_trades < 3:
            return "NO_SIGNAL"       # signal barely fired — flat/sideways market
        if oos_sharpe > 1.0:
            return "TRENDING"        # momentum worked well — trending market
        if oos_sharpe > 0.0:
            return "WEAK_TREND"      # momentum marginally positive
        if oos_sharpe > -1.0:
            return "CHOPPY"          # momentum struggled — mean-reverting
        return "ADVERSE"             # momentum actively hurt — strong reversal

    def _quarter(date_str: str) -> str:
        month = int(date_str[5:7])
        return f"Q{(month - 1) // 3 + 1}"

    window_analysis = []
    param_fingerprints = []

    for i, w in enumerate(windows):
        oos_sharpe = w["oos_sharpe"]
        oos_trades = w["oos_total_trades"]
        is_sharpe  = w["in_sample_sharpe"]
        params     = w["chosen_params"]

        # Param fingerprint — exclude signal_column for comparison
        fingerprint = {
            k: v for k, v in params.items()
            if k != "signal_column"
        }
        param_fingerprints.append(fingerprint)

        window_analysis.append({
            "window":          i + 1,
            "train_period":    f"{w['train_start']} → {w['train_end']}",
            "test_period":     f"{w['test_start']} → {w['test_end']}",
            "test_quarter":    _quarter(w["test_start"]),
            "in_sample_sharpe":   round(is_sharpe, 3),
            "oos_sharpe":         round(oos_sharpe, 3),
            "sharpe_drop":        round(is_sharpe - oos_sharpe, 3),
            "oos_return_pct":     round(w["oos_total_return_pct"], 3),
            "oos_drawdown_pct":   round(w["oos_max_drawdown_pct"], 3),
            "oos_trades":         oos_trades,
            "regime_hint":        _regime_hint(oos_sharpe, oos_trades),
            "chosen_params": {
                "entry_threshold": params.get("entry_threshold"),
                "exit_threshold":  params.get("exit_threshold"),
                "holding_period":  params.get("holding_period"),
                "stop_loss":       params.get("stop_loss"),
                "take_profit":     params.get("take_profit"),
            },
        })

    # -----------------------------------------------------------------------
    # 2. Parameter stability analysis
    # -----------------------------------------------------------------------
    def _fingerprint_str(fp: dict) -> str:
        return json.dumps(fp, sort_keys=True)

    fingerprint_strs = [_fingerprint_str(fp) for fp in param_fingerprints]
    most_common_fp   = Counter(fingerprint_strs).most_common(1)[0]
    stability_pct    = round(most_common_fp[1] / len(fingerprint_strs) * 100, 1)
    most_common_params = json.loads(most_common_fp[0])

    # Track param shifts window-to-window
    param_shifts = []
    for i in range(1, len(fingerprint_strs)):
        if fingerprint_strs[i] != fingerprint_strs[i - 1]:
            param_shifts.append({
                "at_window": i + 1,
                "from": param_fingerprints[i - 1],
                "to":   param_fingerprints[i],
            })

    # Individual param consistency
    param_consistency = {}
    for key in ["entry_threshold", "exit_threshold", "holding_period", "stop_loss", "take_profit"]:
        vals = [fp.get(key) for fp in param_fingerprints]
        unique_vals = list(set(str(v) for v in vals))
        most_common_val = Counter(str(v) for v in vals).most_common(1)[0]
        param_consistency[key] = {
            "most_common_value": param_fingerprints[0][key]
                                 if most_common_val[0] == str(param_fingerprints[0][key])
                                 else most_common_val[0],
            "appeared_in_pct_of_windows": round(most_common_val[1] / len(vals) * 100, 1),
            "n_unique_values":  len(unique_vals),
        }

    param_stability = {
        "stability_score_pct":      stability_pct,
        "most_stable_param_set":    most_common_params,
        "n_param_shifts":           len(param_shifts),
        "param_shifts":             param_shifts[:5],   # cap to 5 for context size
        "per_param_consistency":    param_consistency,
        "interpretation": (
            "VERY_STABLE"   if stability_pct >= 60 else
            "MODERATELY_STABLE" if stability_pct >= 40 else
            "UNSTABLE"
        ),
    }

    # -----------------------------------------------------------------------
    # 3. Seasonality analysis
    # -----------------------------------------------------------------------
    quarter_performance: dict = defaultdict(list)
    for w in window_analysis:
        quarter_performance[w["test_quarter"]].append(w["oos_sharpe"])

    seasonality = {}
    for q, sharpes in sorted(quarter_performance.items()):
        seasonality[q] = {
            "n_windows":     len(sharpes),
            "mean_oos_sharpe": round(statistics.mean(sharpes), 3),
            "best_oos_sharpe": round(max(sharpes), 3),
            "worst_oos_sharpe": round(min(sharpes), 3),
            "positive_windows": sum(1 for s in sharpes if s > 0),
        }

    best_quarter  = max(seasonality, key=lambda q: seasonality[q]["mean_oos_sharpe"])
    worst_quarter = min(seasonality, key=lambda q: seasonality[q]["mean_oos_sharpe"])

    # -----------------------------------------------------------------------
    # 4. Signal health from trade log
    # -----------------------------------------------------------------------
    symbol_stats: dict = defaultdict(lambda: {"trades": 0, "wins": 0, "pnls": []})
    monthly_trades: dict = defaultdict(list)

    for trade in trade_log:
        sym  = trade.get("symbol", "UNKNOWN")
        pnl  = trade.get("pnl_pct", 0.0)
        date = trade.get("entry_date", "")[:7]    # YYYY-MM
        symbol_stats[sym]["trades"] += 1
        symbol_stats[sym]["pnls"].append(pnl)
        if pnl > 0:
            symbol_stats[sym]["wins"] += 1
        monthly_trades[date].append(pnl)

    symbol_breakdown = {}
    for sym, stats in symbol_stats.items():
        pnls = stats["pnls"]
        symbol_breakdown[sym] = {
            "total_trades":  stats["trades"],
            "win_rate_pct":  round(stats["wins"] / stats["trades"] * 100, 1) if stats["trades"] else 0,
            "avg_pnl_pct":   round(statistics.mean(pnls), 3) if pnls else 0,
            "total_pnl_pct": round(sum(pnls), 3),
        }

    # Monthly trade counts — helps identify if signal fires consistently
    monthly_counts = {
        month: {
            "n_trades":   len(pnls),
            "avg_pnl_pct": round(statistics.mean(pnls), 3) if pnls else 0,
        }
        for month, pnls in sorted(monthly_trades.items())
    }

    avg_monthly_trades = round(
        statistics.mean(v["n_trades"] for v in monthly_counts.values()), 1
    ) if monthly_counts else 0

    signal_health = {
        "total_trades":           overall_metrics["total_trades"],
        "avg_monthly_trades":     avg_monthly_trades,
        "overall_win_rate_pct":   overall_metrics["win_rate_pct"],
        "avg_trade_pnl_pct":      overall_metrics["avg_trade_pnl_pct"],
        "best_trade_pnl_pct":     overall_metrics["best_trade_pnl_pct"],
        "worst_trade_pnl_pct":    overall_metrics["worst_trade_pnl_pct"],
        "symbol_breakdown":       symbol_breakdown,
        "monthly_trade_counts":   monthly_counts,
        "signal_firing_regularity": (
            "CONSISTENT"  if avg_monthly_trades >= 4 else
            "INTERMITTENT" if avg_monthly_trades >= 2 else
            "SPARSE"
        ),
    }

    # -----------------------------------------------------------------------
    # 5. Pattern detection
    # -----------------------------------------------------------------------
    oos_sharpes = [w["oos_sharpe"] for w in window_analysis]
    positive_windows = [w for w in window_analysis if w["oos_sharpe"] > 0]
    negative_windows = [w for w in window_analysis if w["oos_sharpe"] <= 0]

    # Longest consecutive streak of positive/negative OOS windows
    def _max_streak(vals: list, positive: bool) -> int:
        max_s = cur_s = 0
        for v in vals:
            if (v > 0) == positive:
                cur_s += 1
                max_s = max(max_s, cur_s)
            else:
                cur_s = 0
        return max_s

    # OOS trend — is performance improving or declining over time?
    n = len(oos_sharpes)
    first_half_mean = statistics.mean(oos_sharpes[:n // 2]) if n >= 2 else 0
    second_half_mean = statistics.mean(oos_sharpes[n // 2:]) if n >= 2 else 0
    trend_direction = (
        "IMPROVING"  if second_half_mean - first_half_mean > 0.3 else
        "DECLINING"  if first_half_mean - second_half_mean > 0.3 else
        "FLAT"
    )

    # Best and worst windows
    best_window  = max(window_analysis, key=lambda w: w["oos_sharpe"])
    worst_window = min(window_analysis, key=lambda w: w["oos_sharpe"])

    patterns = {
        "n_positive_oos_windows":   len(positive_windows),
        "n_negative_oos_windows":   len(negative_windows),
        "pct_positive_windows":     round(len(positive_windows) / len(windows) * 100, 1),
        "max_consecutive_positive": _max_streak(oos_sharpes, True),
        "max_consecutive_negative": _max_streak(oos_sharpes, False),
        "oos_trend":                trend_direction,
        "first_half_mean_oos":      round(first_half_mean, 3),
        "second_half_mean_oos":     round(second_half_mean, 3),
        "best_window": {
            "period":     best_window["test_period"],
            "quarter":    best_window["test_quarter"],
            "oos_sharpe": best_window["oos_sharpe"],
            "regime":     best_window["regime_hint"],
            "params":     best_window["chosen_params"],
        },
        "worst_window": {
            "period":     worst_window["test_period"],
            "quarter":    worst_window["test_quarter"],
            "oos_sharpe": worst_window["oos_sharpe"],
            "regime":     worst_window["regime_hint"],
            "params":     worst_window["chosen_params"],
        },
        "regime_distribution": dict(
            Counter(w["regime_hint"] for w in window_analysis)
        ),
    }

    # -----------------------------------------------------------------------
    # 6. Key questions for the LLM to reason over
    # -----------------------------------------------------------------------
    reasoning_prompts = [
        "Is the overfit gap explained by genuine market regime changes, "
        "or is the strategy fundamentally overfit to noise?",

        f"The best OOS windows were in {best_quarter} and the worst in {worst_quarter}. "
        "Is there a seasonal pattern worth exploiting, or is this random?",

        f"Param stability is {param_stability['interpretation']} "
        f"({stability_pct}% of windows chose the same params). "
        "Does this suggest the strategy has a robust core, or is it fragile?",

        f"The signal fires {signal_health['signal_firing_regularity']} "
        f"(avg {avg_monthly_trades} trades/month). "
        "Is this frequent enough to be statistically meaningful?",

        f"Regime distribution: {patterns['regime_distribution']}. "
        "If most windows are CHOPPY or ADVERSE, should we abandon momentum "
        "or look for a regime filter to only trade when conditions are TRENDING?",

        "Looking at the per-symbol breakdown, are returns concentrated in "
        "one symbol (lucky) or distributed across all symbols (robust)?",

        "Given all of the above, what is the single most important change "
        "you would make to improve this strategy's OOS performance?",
    ]

    return {
        "overall": {
            "signal_column":    summary["signal_column"],
            "best_params":      best_params,
            "in_sample_sharpe": overall_metrics["sharpe_ratio"],
            "oos_sharpe":       round(agg["stitched_oos_sharpe"], 3),
            "overfit_gap":      round(agg["overfit_gap"], 3),
            "n_windows":        len(windows),
            "dataset":          summary["dataset_file"],
        },
        "window_by_window": window_analysis,
        "param_stability":  param_stability,
        "seasonality": {
            "by_quarter":   seasonality,
            "best_quarter": best_quarter,
            "worst_quarter": worst_quarter,
        },
        "signal_health":       signal_health,
        "patterns":            patterns,
        "reasoning_questions": reasoning_prompts,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
