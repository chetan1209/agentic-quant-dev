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
    run_backtest          -- in-sample grid search, returns best params + metrics
    run_walk_forward      -- walk-forward validation, returns OOS Sharpe + overfit gap
    get_recommendation    -- reads latest outputs, returns risk verdict
    get_overfitting_gap   -- quick check: IS Sharpe vs OOS Sharpe from last WF run
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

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

# Build a dataset config that points to the absolute parquet path
# so the data_loader never fails on a relative path resolution
_DEFAULT_DATASET_CFG_PATH = STRATEGY_DIR / "examples" / "dataset_config.json"
import json as _json
_raw_cfg = _json.loads(_DEFAULT_DATASET_CFG_PATH.read_text())
_raw_cfg["file_path"] = str(STRATEGY_DIR / "examples" / "sample_data.parquet")
_DEFAULT_DATASET_CFG_ABS = STRATEGY_DIR / "examples" / "_dataset_config_abs.json"
_DEFAULT_DATASET_CFG_ABS.write_text(_json.dumps(_raw_cfg, indent=2))
_DEFAULT_DATASET_CFG = _DEFAULT_DATASET_CFG_ABS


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
    dataset_config = DatasetConfig.from_json(str(dataset_path or _DEFAULT_DATASET_CFG))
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
    dataset_config = DatasetConfig.from_json(str(dataset_path or _DEFAULT_DATASET_CFG))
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
    Read the latest backtest and walk-forward outputs and return a
    structured risk verdict.

    Call this after both run_backtest and run_walk_forward have completed.
    Applies the full risk analysis and returns a conviction-weighted verdict:
        STRONG_YES, WEAK_YES, NO_UNSTABLE, NO_WEAK_SIGNAL, NO_HIGH_RISK

    Does NOT run new computation — purely reads existing output files.

    Args:
        output_dir: Directory where strategy outputs were written.
    """
    out_dir      = Path(output_dir or _DEFAULT_OUTPUT_DIR)
    summary_path = out_dir / "summary.json"
    wf_path      = out_dir / "walk_forward_report.json"

    log.info("=" * 60)
    log.info("TOOL: get_recommendation called")
    log.info("=" * 60)

    if not summary_path.exists():
        log.warning("No summary.json found — run_backtest must be called first")
        return {
            "status":  "error",
            "message": "No summary.json found. Run run_backtest first.",
        }

    summary = json.loads(summary_path.read_text())
    m       = summary["best_metrics"]

    sharpe       = m.get("sharpe_ratio", 0)
    drawdown     = m.get("max_drawdown_pct", 999)
    total_trades = m.get("total_trades", 0)
    cagr         = m.get("cagr_pct", 0)
    win_rate     = m.get("win_rate_pct", 0)

    issues = []

    # Statistical validity
    if total_trades < 10:
        issues.append(f"Only {total_trades} trades — not statistically meaningful (need >= 10)")
    if total_trades < 20:
        issues.append(f"Only {total_trades} trades — Sharpe may not be reliable (need >= 20)")
    if win_rate > 70:
        issues.append(f"Win rate {win_rate:.1f}% is suspiciously high — possible overfit")
    if sharpe > 4.0:
        issues.append(f"Sharpe {sharpe:.2f} is unrealistically high — likely overfit")

    # Risk-return quality
    if drawdown > 10:
        issues.append(f"Max drawdown {drawdown:.1f}% exceeds hard limit of 10%")
    if cagr > 0 and drawdown > 0 and (cagr / drawdown) < 0.5:
        issues.append(f"CAGR/drawdown ratio {cagr/drawdown:.2f} is poor (need >= 0.5)")

    # Walk-forward check
    wf_verdict  = "NOT_RUN"
    overfit_gap = None
    oos_sharpe  = None

    if wf_path.exists():
        wf          = json.loads(wf_path.read_text())
        agg         = wf.get("aggregate", {})
        overfit_gap = agg.get("overfit_gap")
        oos_sharpe  = agg.get("stitched_oos_sharpe")
        if overfit_gap is not None and overfit_gap > 0.6:
            issues.append(
                f"Overfit gap {overfit_gap:.2f} is large — OOS performance not reliable"
            )
        wf_verdict = (
            "TRUSTWORTHY"    if overfit_gap is not None and overfit_gap < 0.3 else
            "BORDERLINE"     if overfit_gap is not None and overfit_gap < 0.6 else
            "LIKELY_OVERFIT" if overfit_gap is not None else
            "NOT_RUN"
        )

    # Verdict logic
    hard_fail = total_trades < 10 or drawdown > 10 or sharpe > 4.0
    if hard_fail:
        verdict = "NO_HIGH_RISK"
    elif sharpe < 0.8:
        verdict = "NO_WEAK_SIGNAL"
    elif wf_verdict == "LIKELY_OVERFIT":
        verdict = "NO_UNSTABLE"
    elif (
        sharpe >= 1.2 and
        drawdown <= 3.0 and
        total_trades >= 20 and
        not issues and
        wf_verdict in ("TRUSTWORTHY", "NOT_RUN")
    ):
        verdict = "STRONG_YES"
    else:
        verdict = "WEAK_YES"

    log.info("-" * 60)
    log.info("get_recommendation COMPLETE")
    log.info("  Verdict          : %s", verdict)
    log.info("  IS Sharpe        : %.4f", sharpe)
    log.info("  OOS Sharpe       : %s", f"{oos_sharpe:.4f}" if oos_sharpe else "N/A")
    log.info("  Overfit Gap      : %s", f"{overfit_gap:.4f}" if overfit_gap else "N/A")
    log.info("  Max Drawdown     : %.2f%%", drawdown)
    log.info("  Position Size    : %.0f%%", (
        10 if verdict == "STRONG_YES" else
        5  if verdict == "WEAK_YES"   else 0
    ))
    if issues:
        log.info("  Issues:")
        for issue in issues:
            log.info("    - %s", issue)
    log.info("-" * 60)

    return {
        "status":  "success",
        "verdict": verdict,
        "issues":  issues,
        "metrics": {
            "in_sample_sharpe": sharpe,
            "oos_sharpe":       oos_sharpe,
            "overfit_gap":      overfit_gap,
            "max_drawdown_pct": drawdown,
            "cagr_pct":         cagr,
            "win_rate_pct":     win_rate,
            "total_trades":     total_trades,
        },
        "walk_forward_verdict": wf_verdict,
        "best_params":          summary.get("best_strategy_params"),
        "recommended_position_size_pct": (
            0.10 if verdict == "STRONG_YES" else
            0.05 if verdict == "WEAK_YES"   else
            0.0
        ),
        "strategy_spec_path": str(out_dir / "strategy_spec.json"),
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
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
