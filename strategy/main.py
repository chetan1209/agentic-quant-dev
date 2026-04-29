"""
main.py
-------
CLI entry point for the Strategy Builder Agent.

Usage
-----
    python main.py \\
        --signal   examples/signal_package.json \\
        --dataset  examples/dataset_config.json \\
        --constraints examples/constraints.json \\
        --output-dir  outputs/ \\
        [--template threshold_momentum] \\
        [--mandate "minimize drawdown"] \\
        [--llm-search-space] \\
        [--signal-description "5-day price momentum"] \\
        [--asset-class equities] \\
        [--require-llm] \\
        [--verbose]

Exit codes
----------
    0 : Success
    1 : Input / validation error
    2 : Runtime error (backtest failure, etc.)
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

from models import Constraints, DatasetConfig, SignalPackage
from agent import StrategyBuilderAgent


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="strategy_builder",
        description="Strategy Builder Agent — builds and backtests momentum strategies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with example inputs
  python main.py \\
      --signal examples/signal_package.json \\
      --dataset examples/dataset_config.json \\
      --constraints examples/constraints.json \\
      --output-dir outputs/

  # Verbose mode (shows per-backtest progress)
  python main.py --signal ... --dataset ... --constraints ... --verbose
""",
    )

    parser.add_argument(
        "--signal", "-s",
        required=False,
        default=None,
        metavar="PATH",
        help="Path to signal_package.json (optional if --llm-search-space is set)",
    )
    parser.add_argument(
        "--dataset", "-d",
        required=True,
        metavar="PATH",
        help="Path to dataset_config.json",
    )
    parser.add_argument(
        "--constraints", "-c",
        required=True,
        metavar="PATH",
        help="Path to constraints.json",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="outputs",
        metavar="DIR",
        help="Directory to write output JSON files (default: outputs/)",
    )
    parser.add_argument(
        "--template", "-t",
        default="threshold_momentum",
        choices=["threshold_momentum"],
        help="Strategy template to use (default: threshold_momentum)",
    )
    parser.add_argument(
        "--mandate",
        default="",
        metavar="TEXT",
        help=(
            "Free-text investment mandate for LLM-driven ranking, "
            "e.g. 'minimize drawdown' or 'maximize CAGR'. "
            "Requires GEMINI_API_KEY to be set."
        ),
    )
    parser.add_argument(
        "--llm-search-space",
        action="store_true",
        help=(
            "Ask Gemini to propose the parameter search space instead of "
            "reading it from the --signal JSON. Requires GEMINI_API_KEY."
        ),
    )
    parser.add_argument(
        "--signal-description",
        default="",
        metavar="TEXT",
        help="Free-text description of the signal (used with --llm-search-space).",
    )
    parser.add_argument(
        "--asset-class",
        default="equities",
        metavar="TEXT",
        help="Asset class context forwarded to the LLM (default: equities).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help=(
            "Require Gemini for both search-space and mandate ranking: sets "
            "--llm-search-space, requires non-empty --mandate and GEMINI_API_KEY, "
            "and aborts if the API fails or returns invalid JSON (no defaults)."
        ),
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        metavar="NAME",
        help=(
            "Gemini model id (e.g. gemini-2.0-flash, gemini-2.5-flash). "
            "Overrides GEMINI_MODEL; default is env GEMINI_MODEL or gemini-2.0-flash."
        ),
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help=(
            "After in-sample selection, also run an anchored walk-forward grid "
            "search to estimate true out-of-sample Sharpe. Writes "
            "walk_forward_report.json next to the other outputs."
        ),
    )
    parser.add_argument(
        "--train-window-days",
        type=int,
        default=180,
        help="Walk-forward training-window length in calendar days (default: 180).",
    )
    parser.add_argument(
        "--test-window-days",
        type=int,
        default=60,
        help="Walk-forward test-window length in calendar days (default: 60).",
    )
    parser.add_argument(
        "--step-days",
        type=int,
        default=None,
        help=(
            "Calendar days to advance the cursor between walk-forward windows. "
            "Defaults to --test-window-days (no overlap between OOS segments)."
        ),
    )

    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.require_llm:
        if not args.mandate.strip():
            print(
                "[ERROR] --require-llm needs a non-empty --mandate.",
                file=sys.stderr,
            )
            return 1
        args.llm_search_space = True
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            print(
                "[ERROR] --require-llm requires GEMINI_API_KEY "
                "(environment or .env next to main.py).",
                file=sys.stderr,
            )
            return 1
        try:
            from google import genai  # noqa: F401
        except ImportError:
            print(
                "[ERROR] --require-llm requires: pip install google-genai",
                file=sys.stderr,
            )
            return 1

    # ------------------------------------------------------------------ #
    # Load inputs
    # ------------------------------------------------------------------ #
    try:
        # Signal package: required unless --llm-search-space is active
        if args.signal:
            signal_package = SignalPackage.from_json(args.signal)
        elif args.llm_search_space:
            # Minimal placeholder – signal_column must still be known.
            # The LLM will replace all the threshold/period values.
            print(
                "[INFO] --llm-search-space active and no --signal file provided.\n"
                "       Using a stub SignalPackage; LLM will propose all candidate values.\n"
                "       Make sure GEMINI_API_KEY is set and provide the signal column name "
                "via a minimal signal JSON or set signal_column manually."
            )
            # Fall back to example defaults so pipeline is runnable even without a key
            signal_package = SignalPackage.from_json("examples/signal_package.json")
        else:
            print(
                "[ERROR] --signal is required unless --llm-search-space is set.",
                file=sys.stderr,
            )
            return 1

        dataset_config = DatasetConfig.from_json(args.dataset)
        constraints = Constraints.from_json(args.constraints)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"\n[ERROR] Failed to load input files: {exc}", file=sys.stderr)
        return 1

    # ------------------------------------------------------------------ #
    # Run agent
    # ------------------------------------------------------------------ #
    agent = StrategyBuilderAgent(
        template_name=args.template,
        verbose=args.verbose,
        mandate=args.mandate,
        use_llm_search_space=args.llm_search_space,
        signal_description=args.signal_description,
        asset_class=args.asset_class,
        require_llm=args.require_llm,
        gemini_model=args.gemini_model,
        walk_forward=args.walk_forward,
        train_window_days=args.train_window_days,
        test_window_days=args.test_window_days,
        step_days=args.step_days,
    )

    try:
        spec, report, summary = agent.run(
            signal_package=signal_package,
            dataset_config=dataset_config,
            constraints=constraints,
            output_dir=args.output_dir,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] Strategy builder failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"\n[FATAL] Unexpected error: {exc}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
