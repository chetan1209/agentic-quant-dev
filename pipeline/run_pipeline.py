"""
run_pipeline.py — top-level orchestrator that chains all four stages.

Usage:
    # End-to-end demo (synthetic data, no API keys, no TWS)
    python -m pipeline.run_pipeline --demo

    # Real run with already-downloaded parquet, paper IBKR
    python -m pipeline.run_pipeline \\
        --skip-ingestion \\
        --skip-research \\
        --backtest-dataset ingestion/parquet_files/AAPL_book_updates.parquet \\
        --execute-mode paper

Each stage runs as a subprocess with cwd set to the stage's own directory,
which preserves each stage's existing import structure (most stages use
flat `from models import ...` imports that assume cwd is the stage root).

The output of every run is collected under `data/run_<timestamp>/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Allow `python pipeline/run_pipeline.py` as well as `python -m pipeline.run_pipeline`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.adapters import (
    OrderIntent,
    backtest_report_to_orders,
    research_report_to_signal_package,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")


# Stage directories (relative to project root)
INGESTION_DIR = PROJECT_ROOT / "ingestion"
RESEARCH_DIR = PROJECT_ROOT / "research"
STRATEGY_DIR = PROJECT_ROOT / "strategy"
EXECUTION_DIR = PROJECT_ROOT / "execution"
DATA_DIR = PROJECT_ROOT / "data"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="End-to-end agentic quant pipeline: ingest → research → backtest → execute.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Run the demo path: synthetic data, no LLM calls, no TWS connection. "
            "Equivalent to --skip-ingestion --skip-research --execute-mode dry-run, "
            "and uses strategy/examples/sample_data.parquet as the backtest dataset."
        ),
    )
    p.add_argument("--skip-ingestion", action="store_true", help="Skip the ingestion stage.")
    p.add_argument("--skip-research", action="store_true", help="Skip the research stage.")
    p.add_argument("--skip-backtest", action="store_true", help="Skip the strategy backtest stage.")
    p.add_argument(
        "--research-symbol",
        default="SPY",
        help="Ticker the research stage analyses (default: SPY).",
    )
    p.add_argument(
        "--backtest-dataset",
        default=None,
        help=(
            "Path to a parquet file for the backtest. Defaults to "
            "strategy/examples/sample_data.parquet (auto-generated in --demo)."
        ),
    )
    p.add_argument(
        "--default-quantity",
        type=int,
        default=10,
        help="Order quantity per emitted execution order (default: 10).",
    )
    p.add_argument(
        "--walk-forward",
        action="store_true",
        help=(
            "Forwarded to strategy/main.py: run anchored walk-forward grid search "
            "alongside the in-sample fit. Writes walk_forward_report.json into "
            "the run directory."
        ),
    )
    p.add_argument(
        "--train-window-days",
        type=int,
        default=180,
        help="Walk-forward training window in calendar days (default: 180).",
    )
    p.add_argument(
        "--test-window-days",
        type=int,
        default=60,
        help="Walk-forward test window in calendar days (default: 60).",
    )
    p.add_argument(
        "--execute-mode",
        choices=["dry-run", "paper", "live"],
        default="dry-run",
        help=(
            "How to handle the execution stage: "
            "dry-run prints orders without contacting IBKR; "
            "paper submits to a paper TWS/Gateway; "
            "live submits to a live IBKR account (NOT RECOMMENDED for unattended runs)."
        ),
    )
    args = p.parse_args(argv)

    if args.demo:
        args.skip_ingestion = True
        args.skip_research = True
        # demo always dry-runs unless the user explicitly overrode --execute-mode
        if args.execute_mode == "dry-run":
            pass  # already the default
    return args


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def run_subprocess(
    cmd: List[str],
    cwd: Path,
    extra_env: Optional[dict] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    log.info("→ %s   (cwd=%s)", " ".join(cmd), cwd.relative_to(PROJECT_ROOT))
    return subprocess.run(cmd, cwd=str(cwd), env=env, check=check)


def stage_ingestion(args: argparse.Namespace, run_dir: Path) -> None:
    """Run the IEX pcap → parquet pipeline. Requires Vagrant VM running."""
    log.info("─" * 60)
    log.info("STAGE 1: ingestion")
    log.info("─" * 60)
    if args.skip_ingestion:
        log.info("Skipping ingestion (--skip-ingestion or --demo).")
        return
    run_subprocess(
        [
            sys.executable,
            "run_pipeline.py",
            "--ticker-csv", "final_tickers.csv",
            "--start-date", "2022-08-01",
            "--end-date", "2022-08-01",
        ],
        cwd=INGESTION_DIR,
    )


def stage_research(args: argparse.Namespace, run_dir: Path) -> Optional[Path]:
    """Run the 3-agent LLM research pipeline. Requires ANTHROPIC_API_KEY."""
    log.info("─" * 60)
    log.info("STAGE 2: research (LLM strategy ideation)")
    log.info("─" * 60)
    if args.skip_research:
        log.info("Skipping research (--skip-research or --demo).")
        # In demo mode we still surface the existing prebuilt strategy_report.md
        # if it's there, so the adapter has something to chew on.
        prebuilt = RESEARCH_DIR / "strategy_report.md"
        return prebuilt if prebuilt.exists() else None

    run_subprocess([sys.executable, "orchestrator.py"], cwd=RESEARCH_DIR)
    out = RESEARCH_DIR / "strategy_report.md"
    if out.exists():
        shutil.copy(out, run_dir / "strategy_report.md")
    return out


def stage_demo_synthetic_data() -> Path:
    """Generate synthetic OHLCV+momentum parquet for the demo path."""
    log.info("Generating synthetic dataset for demo...")
    run_subprocess(
        [sys.executable, "examples/generate_sample_data.py"],
        cwd=STRATEGY_DIR,
    )
    parquet = STRATEGY_DIR / "examples" / "sample_data.parquet"
    if not parquet.exists():
        raise RuntimeError(f"Synthetic data not produced at {parquet}")
    return parquet


def stage_strategy_backtest(
    args: argparse.Namespace, run_dir: Path, dataset_path: Path
) -> Path:
    """Run the strategy-agent backtest. Outputs go into run_dir/."""
    log.info("─" * 60)
    log.info("STAGE 3: strategy backtest + parameter grid")
    log.info("─" * 60)

    if args.skip_backtest:
        log.info("Skipping backtest. Looking for existing backtest_report.json...")
        existing = run_dir / "backtest_report.json"
        if not existing.exists():
            raise RuntimeError("--skip-backtest set but no prior backtest_report.json")
        return existing

    # Build dataset_config.json for the backtest. We point it at the absolute
    # path so the strategy/main.py subprocess (cwd=strategy/) can resolve it.
    dataset_config = {
        "file_path": str(dataset_path.resolve()),
        "date_column": "date",
        "symbol_column": "symbol",
        "price_column": "close",
        # date filters left None — works for any time range
    }
    dataset_config_path = run_dir / "dataset_config.json"
    dataset_config_path.write_text(json.dumps(dataset_config, indent=2))

    # Re-use strategy-agent's example signal_package and constraints (they
    # match the synthetic data's `momentum_5d` column).
    signal_path = STRATEGY_DIR / "examples" / "signal_package.json"
    constraints_path = STRATEGY_DIR / "examples" / "constraints.json"

    cmd = [
        sys.executable,
        "main.py",
        "--signal", str(signal_path.resolve()),
        "--dataset", str(dataset_config_path.resolve()),
        "--constraints", str(constraints_path.resolve()),
        "--output-dir", str(run_dir.resolve()),
        "--verbose",
    ]
    if args.walk_forward:
        cmd += [
            "--walk-forward",
            "--train-window-days", str(args.train_window_days),
            "--test-window-days", str(args.test_window_days),
        ]
    run_subprocess(cmd, cwd=STRATEGY_DIR)

    report_path = run_dir / "backtest_report.json"
    if not report_path.exists():
        raise RuntimeError(f"Strategy backtest produced no report at {report_path}")
    return report_path


def _build_offline_sizer():
    """Build a PositionSizer from env config without contacting IBKR.

    Returns ``(sizer, portfolio)`` or ``(None, None)`` if the execution package
    isn't importable (e.g. fresh checkout without ``pip install -e execution/``).
    """
    try:
        sys.path.insert(0, str((EXECUTION_DIR / "src").resolve()))
        from ibkr_trading_agent.config import Settings  # type: ignore
        from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService  # type: ignore
        from ibkr_trading_agent.portfolio.position_sizing import PositionSizer  # type: ignore
    except Exception as exc:
        log.warning("Sizer/portfolio unavailable (%s); falling back to --default-quantity.", exc)
        return None, None

    settings = Settings.from_env()
    portfolio = PortfolioService(broker=None, starting_cash=settings.portfolio_starting_cash)
    sizer = PositionSizer(settings.sizing, portfolio=portfolio)
    return sizer, portfolio


def stage_execution(
    args: argparse.Namespace, run_dir: Path, report_path: Path
) -> List[OrderIntent]:
    """Read backtest report → emit IBKR orders (or print them in dry-run)."""
    log.info("─" * 60)
    log.info("STAGE 4: execution (mode=%s)", args.execute_mode)
    log.info("─" * 60)

    sizer, portfolio = _build_offline_sizer()
    orders = backtest_report_to_orders(
        report_path, default_quantity=args.default_quantity, sizer=sizer
    )
    if not orders:
        log.warning("No orders emitted — backtest had no closed trades.")
        return orders

    log.info("Emitted %d order(s) from backtest report:", len(orders))
    for o in orders:
        log.info("  %s %d %s @ ref=%.2f  — %s",
                 o.side, o.quantity, o.symbol, o.reference_price, o.rationale)

    orders_path = run_dir / "orders.json"
    orders_path.write_text(json.dumps([o.to_dict() for o in orders], indent=2))
    log.info("Orders written to %s", orders_path.relative_to(PROJECT_ROOT))

    if portfolio is not None:
        for o in orders:
            portfolio.apply_fill(o.symbol, o.side, o.quantity, o.reference_price)
        snapshot_path = run_dir / "portfolio_snapshot.json"
        portfolio.save_snapshot(snapshot_path)
        log.info("Portfolio snapshot written to %s", snapshot_path.relative_to(PROJECT_ROOT))

    if args.execute_mode == "dry-run":
        log.info("[DRY-RUN] Not contacting IBKR.")
        return orders

    if args.execute_mode == "live":
        log.warning("=" * 60)
        log.warning("LIVE MODE — real money will be placed. Aborting unless you")
        log.warning("set CONFIRM_LIVE=yes in the environment.")
        log.warning("=" * 60)
        if os.environ.get("CONFIRM_LIVE", "") != "yes":
            log.error("CONFIRM_LIVE not set; refusing to send live orders.")
            return orders

    # paper / live path: invoke execution CLI per order
    extra_env = {
        "PYTHONPATH": str((EXECUTION_DIR / "src").resolve())
                       + os.pathsep
                       + os.environ.get("PYTHONPATH", "")
    }
    for o in orders:
        try:
            run_subprocess(
                [sys.executable, "-m", "ibkr_trading_agent.cli"] + o.to_cli_args(),
                cwd=EXECUTION_DIR,
                extra_env=extra_env,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            log.error("Order failed for %s: %s", o.symbol, exc)

    return orders


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = DATA_DIR / f"run_{timestamp}"
    run_dir.mkdir()
    log.info("Run directory: %s", run_dir.relative_to(PROJECT_ROOT))

    # Stage 1: ingestion
    stage_ingestion(args, run_dir)

    # Stage 2: research
    research_output = stage_research(args, run_dir)

    # Stage 3a: ensure we have a backtest dataset
    if args.backtest_dataset:
        dataset_path = Path(args.backtest_dataset).resolve()
        if not dataset_path.exists():
            log.error("Backtest dataset not found: %s", dataset_path)
            return 1
    elif args.demo:
        dataset_path = stage_demo_synthetic_data()
    else:
        # Default: try strategy/examples/sample_data.parquet, else synthesise.
        default = STRATEGY_DIR / "examples" / "sample_data.parquet"
        dataset_path = default if default.exists() else stage_demo_synthetic_data()

    # Stage 3b: backtest
    report_path = stage_strategy_backtest(args, run_dir, dataset_path)

    # Stage 4: execution
    orders = stage_execution(args, run_dir, report_path)

    log.info("=" * 60)
    log.info("PIPELINE COMPLETE")
    log.info("Run dir : %s", run_dir.relative_to(PROJECT_ROOT))
    log.info("Orders  : %d", len(orders))
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
