"""
evaluator.py
------------
Generates the parameter grid, fans out backtests across the grid, applies
quality filters, and ranks strategy results.

This module is the "brain" of the grid-search layer — it sits between the
backtester (which evaluates one parameter set) and the agent (which calls
evaluate_all and picks the winner).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from models import Constraints, SignalPackage
from templates import BaseTemplate
from backtester import run_backtest
from metrics import compute_metrics

logger = logging.getLogger(__name__)


def generate_param_grid(
    signal_package: SignalPackage,
    constraints: Constraints,
) -> List[Dict[str, Any]]:
    """
    Build all parameter combinations from the signal package search space.

    Each combination becomes one row in the grid.  The grid is capped at
    ``constraints.max_strategies`` entries (random subsample if over limit).

    Parameters
    ----------
    signal_package : SignalPackage
        Defines the search axes (thresholds, holding periods, etc.).
    constraints : Constraints
        Provides the ``max_strategies`` cap.

    Returns
    -------
    list of dict
        Each dict is a complete parameter set ready for the template.
    """
    axes = {
        "entry_threshold": signal_package.entry_threshold_values,
        "exit_threshold": signal_package.exit_threshold_values,
        "holding_period": signal_package.holding_period_values,
        "stop_loss": signal_package.stop_loss_values,
        "take_profit": signal_package.take_profit_values,
    }

    keys = list(axes.keys())
    values = list(axes.values())
    combos = list(itertools.product(*values))

    grid = [dict(zip(keys, combo)) for combo in combos]

    # Add the signal column to each param dict so backtester can access it
    for p in grid:
        p["signal_column"] = signal_package.signal_column

    logger.info("Full grid size: %d combinations", len(grid))

    if len(grid) > constraints.max_strategies:
        rng = np.random.default_rng(seed=42)
        indices = rng.choice(len(grid), size=constraints.max_strategies, replace=False)
        grid = [grid[i] for i in sorted(indices)]
        logger.info("Grid capped to %d combinations", len(grid))

    return grid


def evaluate_all(
    df: pd.DataFrame,
    template: BaseTemplate,
    param_grid: List[Dict[str, Any]],
    constraints: Constraints,
    dataset_config: Any,  # DatasetConfig
) -> List[Dict[str, Any]]:
    """
    Run backtests for every parameter combination and collect results.

    Parameters
    ----------
    df : pd.DataFrame
        Full pre-processed dataset.
    template : BaseTemplate
        Instantiated strategy template.
    param_grid : list of dict
        From ``generate_param_grid``.
    constraints : Constraints
        Backtest and filter constraints.
    dataset_config : DatasetConfig
        Column name metadata passed through to the backtester.

    Returns
    -------
    list of dict
        Each element has keys ``params``, ``metrics``, ``trade_log``,
        ``equity_curve``.  The list is **not yet ranked** — call
        ``rank_strategies`` next.
    """
    results = []
    total = len(param_grid)

    for idx, params in enumerate(param_grid):
        logger.debug(
            "Evaluating strategy %d/%d: entry=%.4f exit=%.4f hold=%d",
            idx + 1,
            total,
            params.get("entry_threshold", 0),
            params.get("exit_threshold", 0),
            params.get("holding_period", 0),
        )

        try:
            raw = run_backtest(df, template, params, constraints, dataset_config)
        except Exception as exc:
            logger.warning("Backtest %d failed: %s", idx + 1, exc)
            continue

        m = compute_metrics(
            equity_curve=raw["equity_curve"],
            trade_log=raw["trade_log"],
            initial_capital=constraints.initial_capital,
        )

        results.append(
            {
                "params": params,
                "metrics": m,
                "trade_log": raw["trade_log"],
                "equity_curve": raw["equity_curve"],
            }
        )

    logger.info("Completed %d/%d backtests successfully", len(results), total)
    return results


def rank_strategies(
    results: List[Dict[str, Any]],
    constraints: Constraints,
    ranking_fn: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Filter out strategies that violate minimum quality thresholds, then rank
    the remainder by the provided *ranking_fn* (or Sharpe ratio by default).

    Parameters
    ----------
    results : list of dict
        Raw results from ``evaluate_all``.
    constraints : Constraints
        Provides ``min_sharpe`` and ``min_trades`` filter thresholds.
    ranking_fn : callable, optional
        A function ``fn(result_dict) -> float`` used as the sort key.
        Higher return value = better rank.  When *None* (default) the
        strategy is ranked by descending Sharpe ratio (original behaviour).

    Returns
    -------
    list of dict
        Filtered and ranked results. Index 0 is the best strategy.
        Each dict gains a ``rank`` key (1-indexed).
    """
    passing = [
        r for r in results
        if r["metrics"]["sharpe_ratio"] >= constraints.min_sharpe
        and r["metrics"]["total_trades"] >= constraints.min_trades
    ]

    logger.info(
        "%d/%d strategies pass quality filters (min_sharpe=%.2f, min_trades=%d)",
        len(passing),
        len(results),
        constraints.min_sharpe,
        constraints.min_trades,
    )

    key = ranking_fn if ranking_fn is not None else (
        lambda r: r["metrics"]["sharpe_ratio"]
    )
    if ranking_fn is not None:
        logger.info(
            "rank_strategies: using mandate / weighted ranking (not plain Sharpe)."
        )
    else:
        logger.info("rank_strategies: using default Sharpe-ratio ranking.")

    ranked = sorted(passing, key=key, reverse=True)

    for i, r in enumerate(ranked):
        r["rank"] = i + 1

    return ranked
