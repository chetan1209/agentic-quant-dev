
from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import json

from models import (
    Constraints,
    DatasetConfig,
    SignalPackage,
    StrategySpec,
    BacktestReport,
    BacktestSummary,
)
from data_loader import load_dataset
from templates import get_template
from evaluator import (
    generate_param_grid,
    evaluate_all,
    rank_strategies,
    walk_forward_evaluate,
)
from llm_advisor import LLMAdvisor

logger = logging.getLogger(__name__)


class StrategyBuilderAgent:
    """
    Orchestrates the full strategy-building pipeline.

    Steps
    -----
    1. Validate inputs.
    2. Load and verify the dataset.
    3. Select the strategy template.
    4. Generate the parameter grid (optionally via LLM).
    5. Run backtests for all parameter combinations.
    6. Compute and rank strategies (optionally via LLM mandate).
    7. Package and optionally save outputs.

    Parameters
    ----------
    template_name : str
        Strategy template to use. Defaults to 'threshold_momentum'.
    verbose : bool
        If True, set logging level to DEBUG for detailed progress info.
    mandate : str
        Optional free-text investment objective passed to the LLM to derive
        a ranking criterion (e.g. ``"minimize drawdown"``).  When empty the
        default Sharpe-ratio ranking is used.
    use_llm_search_space : bool
        If True, ask the LLM to propose the parameter search space instead of
        relying solely on the values in *signal_package*.  The signal column
        name is still taken from *signal_package*; only the candidate values
        are replaced.  Falls back to the JSON-provided values if the LLM call
        fails.
    signal_description : str
        Free-text description of the signal forwarded to the LLM when
        *use_llm_search_space* is True (e.g. ``"5-day price momentum score""``).
    asset_class : str
        Asset class context forwarded to the LLM (e.g. ``"equities"``).
    require_llm : bool
        If True, both LLM paths must succeed: ``use_llm_search_space`` must be
        True, ``mandate`` must be non-empty, and any Gemini failure or bad JSON
        raises ``RuntimeError`` instead of falling back to defaults.
    gemini_model : str, optional
        LLM model id passed to ``LLMAdvisor``. If ``None``, uses
        ``NCSA_MODEL`` env or the default Llama 4 model.
    """

    DEFAULT_TEMPLATE = "threshold_momentum"

    def __init__(
        self,
        template_name: str = DEFAULT_TEMPLATE,
        verbose: bool = False,
        mandate: str = "",
        use_llm_search_space: bool = False,
        signal_description: str = "",
        asset_class: str = "equities",
        require_llm: bool = False,
        gemini_model: Optional[str] = None,
        walk_forward: bool = False,
        train_window_days: int = 180,
        test_window_days: int = 60,
        step_days: Optional[int] = None,
    ) -> None:
        self.template_name = template_name
        self.mandate = mandate
        self.use_llm_search_space = use_llm_search_space
        self.signal_description = signal_description
        self.asset_class = asset_class
        self._require_llm = require_llm
        self._advisor = LLMAdvisor(model=gemini_model)
        self.walk_forward = walk_forward
        self.train_window_days = train_window_days
        self.test_window_days = test_window_days
        self.step_days = step_days
        if verbose:
            logging.basicConfig(
                level=logging.DEBUG,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            )
        else:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(message)s",
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        signal_package: SignalPackage,
        dataset_config: DatasetConfig,
        constraints: Constraints,
        output_dir: Optional[str] = None,
    ) -> Tuple[StrategySpec, BacktestReport, BacktestSummary]:
        """
        Execute the full strategy-building pipeline.

        Parameters
        ----------
        signal_package : SignalPackage
            Signal definition and parameter search space.
        dataset_config : DatasetConfig
            Dataset location and column names.
        constraints : Constraints
            Grid-search and quality-filter constraints.
        output_dir : str, optional
            Directory to write JSON outputs. If None outputs are not saved.

        Returns
        -------
        (StrategySpec, BacktestReport, BacktestSummary)

        Raises
        ------
        ValueError
            If validation fails or no strategies pass the quality filters.
        """
        logger.info("=" * 60)
        logger.info("Strategy Builder Agent starting")
        logger.info("LLM model    : %s", self._advisor.model)
        logger.info("Template : %s", self.template_name)
        logger.info("Signal   : %s", signal_package.signal_column)
        logger.info("Dataset  : %s", dataset_config.file_path)
        if self.mandate:
            logger.info("Mandate  : %s", self.mandate)
        if self.use_llm_search_space:
            logger.info("LLM search space : ENABLED")
        if self._require_llm:
            logger.info("LLM required : YES (no fallback to defaults)")
        logger.info("=" * 60)

        if self._require_llm:
            if not self.mandate.strip():
                raise RuntimeError(
                    "require_llm=True requires a non-empty mandate (investment objective)."
                )
            if not self.use_llm_search_space:
                raise RuntimeError(
                    "require_llm=True requires use_llm_search_space=True "
                    "(LLM must propose the parameter grid)."
                )

        # Step 1 — Validate inputs
        self._validate_inputs(signal_package, dataset_config, constraints)

        # Step 2 — Load dataset
        logger.info("[1/6] Loading dataset …")
        df = load_dataset(
            dataset_config,
            required_columns=[signal_package.signal_column],
            signal_formula=signal_package.signal_formula,
        )

        # Step 3 — Select template
        logger.info("[2/6] Selecting template '%s' …", self.template_name)
        template = get_template(self.template_name)

        # Step 4 — Generate parameter grid (optionally via LLM)
        logger.info("[3/6] Generating parameter grid …")
        if self.use_llm_search_space:
            logger.info("Requesting search space from LLM …")
            llm_space = self._advisor.suggest_search_space(
                signal_column=signal_package.signal_column,
                signal_description=self.signal_description,
                asset_class=self.asset_class,
                strict=self._require_llm,
            )
            # Overlay LLM suggestions onto the existing signal_package
            signal_package = SignalPackage(
                signal_column=signal_package.signal_column,
                entry_threshold_values=llm_space.get(
                    "entry_threshold_values",
                    signal_package.entry_threshold_values,
                ),
                exit_threshold_values=llm_space.get(
                    "exit_threshold_values",
                    signal_package.exit_threshold_values,
                ),
                holding_period_values=llm_space.get(
                    "holding_period_values",
                    signal_package.holding_period_values,
                ),
                stop_loss_values=llm_space.get(
                    "stop_loss_values",
                    signal_package.stop_loss_values,
                ),
                take_profit_values=llm_space.get(
                    "take_profit_values",
                    signal_package.take_profit_values,
                ),
            )
            logger.info(
                "LLM search space applied: entry=%s exit=%s hold=%s",
                signal_package.entry_threshold_values,
                signal_package.exit_threshold_values,
                signal_package.holding_period_values,
            )

        param_grid = generate_param_grid(signal_package, constraints)
        logger.info("Grid contains %d parameter combinations", len(param_grid))

        # Step 5 — Run backtests
        logger.info("[4/6] Running %d backtests …", len(param_grid))
        raw_results = evaluate_all(df, template, param_grid, constraints, dataset_config)

        if not raw_results:
            raise ValueError(
                "All backtests failed. Check dataset integrity and signal column values."
            )

        # Step 6 — Derive ranking objective (optionally via LLM) and rank
        logger.info("[5/6] Ranking strategies …")
        if self.mandate.strip():
            ranking_fn = self._advisor.suggest_ranking_objective(
                self.mandate,
                strict=self._require_llm,
            )
        else:
            logger.info(
                "suggest_ranking_objective: empty mandate – using default Sharpe sort."
            )
            ranking_fn = None
        ranked = rank_strategies(raw_results, constraints, ranking_fn=ranking_fn)

        if not ranked:
            raise ValueError(
                f"No strategies passed quality filters "
                f"(min_sharpe={constraints.min_sharpe}, "
                f"min_trades={constraints.min_trades}). "
                f"Try relaxing the constraints."
            )

        best = ranked[0]

        # Step 6.5 — Walk-forward (out-of-sample) evaluation, if requested.
        # The in-sample best is still the headline result; walk-forward gives an
        # independent OOS Sharpe so the overfit gap is visible.
        wf_report = None
        if self.walk_forward:
            logger.info(
                "Walk-forward enabled: train=%d days, test=%d days, step=%s days",
                self.train_window_days,
                self.test_window_days,
                self.step_days if self.step_days is not None else self.test_window_days,
            )
            try:
                wf_report = walk_forward_evaluate(
                    df=df,
                    template=template,
                    signal_package=signal_package,
                    constraints=constraints,
                    dataset_config=dataset_config,
                    train_window_days=self.train_window_days,
                    test_window_days=self.test_window_days,
                    step_days=self.step_days,
                    ranking_fn=ranking_fn,
                )
            except ValueError as exc:
                logger.warning("Walk-forward skipped: %s", exc)

        # Step 7 — Package outputs
        logger.info("[6/6] Packaging outputs …")
        spec = StrategySpec(
            template_name=self.template_name,
            params=best["params"],
            rank=1,
            sharpe_ratio=best["metrics"]["sharpe_ratio"],
        )

        report = BacktestReport(
            strategy_spec=spec,
            trade_log=best["trade_log"],
            equity_curve=best["equity_curve"],
            metrics=best["metrics"],
        )

        summary = BacktestSummary(
            total_strategies_evaluated=len(raw_results),
            strategies_passing_filters=len(ranked),
            best_strategy_params=best["params"],
            best_metrics=best["metrics"],
            signal_column=signal_package.signal_column,
            dataset_file=dataset_config.file_path,
            generated_at=datetime.datetime.utcnow().isoformat() + "Z",
        )

        # Optionally save
        if output_dir:
            self._save_outputs(spec, report, summary, output_dir)
            if wf_report is not None:
                wf_path = Path(output_dir) / "walk_forward_report.json"
                with wf_path.open("w") as fh:
                    json.dump(wf_report, fh, indent=2, default=str)
                logger.info("  -> walk_forward_report.json")

        self._print_summary(summary)
        if wf_report is not None:
            self._print_walk_forward_summary(wf_report)

        return spec, report, summary

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_inputs(
        sp: SignalPackage,
        dc: DatasetConfig,
        c: Constraints,
    ) -> None:
        """Run lightweight validation before any I/O."""
        errors = []

        if not sp.signal_column:
            errors.append("signal_package.signal_column must not be empty.")
        if not sp.entry_threshold_values:
            errors.append("signal_package.entry_threshold_values must not be empty.")
        if not sp.exit_threshold_values:
            errors.append("signal_package.exit_threshold_values must not be empty.")
        if not sp.holding_period_values:
            errors.append("signal_package.holding_period_values must not be empty.")
        if any(h <= 0 for h in sp.holding_period_values):
            errors.append("All holding_period_values must be positive integers.")

        if not dc.file_path:
            errors.append("dataset_config.file_path must not be empty.")

        if c.max_strategies < 1:
            errors.append("constraints.max_strategies must be >= 1.")
        if not (0 < c.position_size_pct <= 1):
            errors.append("constraints.position_size_pct must be in (0, 1].")
        if c.initial_capital <= 0:
            errors.append("constraints.initial_capital must be positive.")

        if errors:
            raise ValueError(
                "Input validation failed:\n" + "\n".join(f"  • {e}" for e in errors)
            )

    @staticmethod
    def _save_outputs(
        spec: StrategySpec,
        report: BacktestReport,
        summary: BacktestSummary,
        output_dir: str,
    ) -> None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        spec_path = os.path.join(output_dir, "strategy_spec.json")
        report_path = os.path.join(output_dir, "backtest_report.json")
        summary_path = os.path.join(output_dir, "summary.json")

        spec.to_json(spec_path)
        report.to_json(report_path)
        summary.to_json(summary_path)

        logger.info("Outputs saved to '%s':", output_dir)
        logger.info("  → strategy_spec.json")
        logger.info("  → backtest_report.json")
        logger.info("  → summary.json")

    @staticmethod
    def _print_walk_forward_summary(wf: Dict[str, Any]) -> None:
        agg = wf["aggregate"]
        cfg = wf["config"]
        print("\n" + "=" * 60)
        print("  WALK-FORWARD (OUT-OF-SAMPLE) RESULTS")
        print("=" * 60)
        print(f"  Windows                 : {cfg['n_windows']}")
        print(f"  Train / test / step (d) : {cfg['train_window_days']} / "
              f"{cfg['test_window_days']} / {cfg['step_days']}")
        print("-" * 60)
        print(f"  Mean in-sample Sharpe   : {agg['mean_in_sample_sharpe']:.4f}")
        print(f"  Mean OOS Sharpe         : {agg['mean_oos_sharpe']:.4f}")
        print(f"  Stitched OOS Sharpe     : {agg['stitched_oos_sharpe']:.4f}")
        print(f"  Stitched OOS return     : {agg['stitched_oos_total_return_pct']:.2f} %")
        print(f"  Stitched OOS drawdown   : {agg['stitched_oos_max_drawdown_pct']:.2f} %")
        print(f"  Stitched OOS trades     : {agg['stitched_oos_total_trades']}")
        print(f"  Overfit gap (IS - OOS)  : {agg['overfit_gap']:.4f}")
        print("=" * 60 + "\n")

    @staticmethod
    def _print_summary(s: BacktestSummary) -> None:
        m = s.best_metrics
        print("\n" + "=" * 60)
        print("  STRATEGY BUILDER AGENT — RESULTS")
        print("=" * 60)
        print(f"  Strategies evaluated : {s.total_strategies_evaluated}")
        print(f"  Strategies passing   : {s.strategies_passing_filters}")
        print(f"  Signal column        : {s.signal_column}")
        print("-" * 60)
        print("  BEST STRATEGY METRICS")
        print(f"  Sharpe Ratio         : {m['sharpe_ratio']:.4f}")
        print(f"  CAGR                 : {m['cagr_pct']:.2f} %")
        print(f"  Total Return         : {m['total_return_pct']:.2f} %")
        print(f"  Max Drawdown         : {m['max_drawdown_pct']:.2f} %")
        print(f"  Win Rate             : {m['win_rate_pct']:.2f} %")
        print(f"  Total Trades         : {m['total_trades']}")
        print(f"  Final Portfolio      : ${m['final_portfolio_value']:,.2f}")
        print(f"  Total PnL (USD)      : ${m['total_pnl_dollar']:,.2f}")
        print("=" * 60)
        params = s.best_strategy_params
        print("  BEST STRATEGY PARAMS")
        for k, v in params.items():
            print(f"  {k:<28} {v}")
        print("=" * 60 + "\n")
