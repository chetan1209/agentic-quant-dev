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

import json
import logging
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import requests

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
_NCSA_API_KEY = os.environ.get("NCSA_API_KEY", "").strip()
_NCSA_MODEL   = os.environ.get("NCSA_MODEL", "llama4:16x17b").strip()
_NCSA_COURSE  = os.environ.get("NCSA_COURSE_NAME", "IE-421_chetan").strip()
_HAS_NCSA     = bool(_NCSA_API_KEY)

if not _HAS_NCSA:
    log.warning("NCSA_API_KEY not set — get_recommendation will use mechanical fallback")


def _collect_stream(response: requests.Response) -> str:
    """Collect a streaming NCSA SSE response into a single string."""
    parts = []
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload.strip() == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
            delta = chunk["choices"][0].get("delta", {}).get("content", "")
            if delta:
                parts.append(delta)
        except (json.JSONDecodeError, KeyError, IndexError):
            continue
    return "".join(parts).strip()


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

    df       = load_dataset(dataset_config, required_columns=[signal_package.signal_column])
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
        log.info("Calling Claude for qualitative reasoning …")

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
            response = requests.post(
                _NCSA_URL,
                json={
                    "model":          _NCSA_MODEL,
                    "messages": [
                        {"role": "system", "content": _ORCHESTRATOR_PROMPT},
                        {"role": "user",   "content": user_message},
                    ],
                    "api_key":        _NCSA_API_KEY,
                    "course_name":    _NCSA_COURSE,
                    "stream":         True,
                    "temperature":    0.1,
                    "retrieval_only": False,
                },
                timeout=120,
                stream=True,
            )
            response.raise_for_status()
            raw_text = _collect_stream(response)
            llm_result = json.loads(raw_text)
        except Exception as exc:
            log.warning("NCSA API call failed (%s) — falling back to mechanical verdict", exc)

        if llm_result:
            log.info("-" * 60)
            log.info("get_recommendation COMPLETE (llm)")
            log.info("  Verdict      : %s", llm_result.get("verdict"))
            log.info("  Reason       : %s", llm_result.get("one_line_reason", ""))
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
# Tool 4: get_overfitting_gap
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
