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
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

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


# ---------------------------------------------------------------------------
# Walk-forward evaluation (out-of-sample)
# ---------------------------------------------------------------------------

def walk_forward_evaluate(
    df: pd.DataFrame,
    template: BaseTemplate,
    signal_package: SignalPackage,
    constraints: Constraints,
    dataset_config: Any,
    train_window_days: int = 180,
    test_window_days: int = 60,
    step_days: Optional[int] = None,
    ranking_fn: Optional[Callable[[Dict[str, Any]], float]] = None,
    use_bar_windows: bool = False,
) -> Dict[str, Any]:
    """Anchored walk-forward grid search.

    For each window:
      1. Grid-search on ``train`` (the most recent ``train_window_days`` days
         ending at ``cursor``).
      2. Pick the best parameter set via ``ranking_fn`` (defaults to Sharpe).
      3. Backtest those frozen parameters on the next ``test_window_days`` days.

    Returns a dict with per-window results plus an aggregate report covering
    the concatenated test segments — this is the genuine out-of-sample
    performance to compare against the in-sample Sharpe.

    Parameters
    ----------
    train_window_days, test_window_days
        Window sizes. When ``use_bar_windows=False`` (default): calendar days.
        When ``use_bar_windows=True``: number of bars (rows), useful for
        intraday datasets where the date range is only a few days.
    step_days
        How far to advance the cursor between windows (same unit as windows).
        Defaults to ``test_window_days``.
    use_bar_windows
        If True, interpret train/test/step as bar counts rather than calendar
        days. Enables walk-forward on short intraday datasets.
    ranking_fn
        Same signature as in ``rank_strategies``. Default is descending Sharpe.
    """
    date_col = dataset_config.date_column
    if date_col not in df.columns:
        raise ValueError(f"walk-forward requires a '{date_col}' column on the dataset.")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    key_fn = ranking_fn if ranking_fn is not None else (
        lambda r: r["metrics"]["sharpe_ratio"]
    )

    grid = generate_param_grid(signal_package, constraints)
    logger.info("Walk-forward grid size: %d  use_bar_windows=%s", len(grid), use_bar_windows)

    windows: List[Dict[str, Any]] = []

    # ── Bar-based walk-forward (for intraday / short datasets) ──────────────
    if use_bar_windows:
        train_bars = train_window_days   # reuse param name as bar count
        test_bars  = test_window_days
        step_bars  = step_days if step_days is not None else test_bars
        n          = len(df)

        if train_bars + test_bars > n:
            raise ValueError(
                f"Dataset has {n} bars, not enough for "
                f"train={train_bars} + test={test_bars} bars."
            )

        cursor = train_bars
        while cursor + test_bars <= n:
            train_df = df.iloc[cursor - train_bars : cursor].copy()
            test_df  = df.iloc[cursor : cursor + test_bars].copy()

            if train_df.empty or test_df.empty:
                cursor += step_bars
                continue

            in_sample = evaluate_all(train_df, template, grid, constraints, dataset_config)
            if not in_sample:
                logger.warning(
                    "Walk-forward bar window [%d..%d] produced no in-sample results; skipping.",
                    cursor - train_bars, cursor,
                )
                cursor += step_bars
                continue

            in_sample_sorted = sorted(in_sample, key=key_fn, reverse=True)
            best_in_sample   = in_sample_sorted[0]
            chosen_params    = best_in_sample["params"]

            oos_raw = run_backtest(test_df, template, chosen_params, constraints, dataset_config)
            oos_metrics = compute_metrics(
                equity_curve=oos_raw["equity_curve"],
                trade_log=oos_raw["trade_log"],
                initial_capital=constraints.initial_capital,
            )

            t_start = df[date_col].iloc[cursor - train_bars]
            t_end   = df[date_col].iloc[cursor - 1]
            o_start = df[date_col].iloc[cursor]
            o_end   = df[date_col].iloc[min(cursor + test_bars - 1, n - 1)]

            windows.append({
                "train_start": str(t_start),
                "train_end":   str(t_end),
                "test_start":  str(o_start),
                "test_end":    str(o_end),
                "chosen_params":       chosen_params,
                "in_sample_sharpe":    best_in_sample["metrics"]["sharpe_ratio"],
                "oos_sharpe":          oos_metrics["sharpe_ratio"],
                "oos_total_return_pct": oos_metrics["total_return_pct"],
                "oos_max_drawdown_pct": oos_metrics["max_drawdown_pct"],
                "oos_total_trades":    oos_metrics["total_trades"],
                "oos_trade_log":       oos_raw["trade_log"],
                "oos_equity_curve":    oos_raw["equity_curve"],
            })

            logger.info(
                "Walk-forward bars [%d..%d]: IS Sharpe=%.3f, OOS Sharpe=%.3f",
                cursor - train_bars, cursor + test_bars,
                best_in_sample["metrics"]["sharpe_ratio"],
                oos_metrics["sharpe_ratio"],
            )

            cursor += step_bars

    # ── Calendar-day walk-forward (original logic, for daily datasets) ───────
    else:
        start = df[date_col].min()
        end = df[date_col].max()
        train_delta = timedelta(days=train_window_days)
        test_delta = timedelta(days=test_window_days)
        step = timedelta(days=step_days if step_days is not None else test_window_days)

        if start + train_delta + test_delta > end:
            raise ValueError(
                f"Dataset spans {(end - start).days} days, not enough for "
                f"train={train_window_days} + test={test_window_days}."
            )

        cursor = start + train_delta

        while cursor + test_delta <= end:
            train_start = cursor - train_delta
            train_mask = (df[date_col] >= train_start) & (df[date_col] < cursor)
            test_mask = (df[date_col] >= cursor) & (df[date_col] < cursor + test_delta)
            train_df = df.loc[train_mask].copy()
            test_df = df.loc[test_mask].copy()

            if train_df.empty or test_df.empty:
                cursor += step
                continue

            in_sample = evaluate_all(train_df, template, grid, constraints, dataset_config)
            if not in_sample:
                logger.warning(
                    "Walk-forward window train=%s..%s produced no in-sample results; skipping.",
                    train_start.date(), cursor.date(),
                )
                cursor += step
                continue

            in_sample_sorted = sorted(in_sample, key=key_fn, reverse=True)
            best_in_sample = in_sample_sorted[0]
            chosen_params = best_in_sample["params"]

            oos_raw = run_backtest(test_df, template, chosen_params, constraints, dataset_config)
            oos_metrics = compute_metrics(
                equity_curve=oos_raw["equity_curve"],
                trade_log=oos_raw["trade_log"],
                initial_capital=constraints.initial_capital,
            )

            windows.append({
                "train_start": str(train_start.date()),
                "train_end": str(cursor.date()),
                "test_start": str(cursor.date()),
                "test_end": str((cursor + test_delta).date()),
                "chosen_params": chosen_params,
                "in_sample_sharpe": best_in_sample["metrics"]["sharpe_ratio"],
                "oos_sharpe": oos_metrics["sharpe_ratio"],
                "oos_total_return_pct": oos_metrics["total_return_pct"],
                "oos_max_drawdown_pct": oos_metrics["max_drawdown_pct"],
                "oos_total_trades": oos_metrics["total_trades"],
                "oos_trade_log": oos_raw["trade_log"],
                "oos_equity_curve": oos_raw["equity_curve"],
            })

            logger.info(
                "Walk-forward [%s -> %s]: IS Sharpe=%.3f, OOS Sharpe=%.3f, OOS return=%.2f%%",
                cursor.date(),
                (cursor + test_delta).date(),
                best_in_sample["metrics"]["sharpe_ratio"],
                oos_metrics["sharpe_ratio"],
                oos_metrics["total_return_pct"],
            )

            cursor += step

    if not windows:
        raise ValueError(
            "Walk-forward produced zero windows. Check window sizes vs dataset span."
        )

    aggregate = _aggregate_walk_forward(windows, constraints.initial_capital)
    # Compute step size for reporting — timedelta in day-mode, int in bar-mode
    _step_val = (step_days or test_window_days)
    return {
        "windows": windows,
        "aggregate": aggregate,
        "config": {
            "train_window_days": train_window_days,
            "test_window_days": test_window_days,
            "step_days": _step_val,
            "use_bar_windows": use_bar_windows,
            "n_windows": len(windows),
        },
    }


def _aggregate_walk_forward(
    windows: List[Dict[str, Any]],
    initial_capital: float,
) -> Dict[str, Any]:
    """Stitch all per-window OOS trade logs into one summary."""
    combined_trades: List[Dict[str, Any]] = []
    for w in windows:
        combined_trades.extend(w["oos_trade_log"])
    combined_trades.sort(key=lambda t: t.get("exit_date", ""))

    capital = initial_capital
    equity: Dict[str, float] = {}
    for trade in combined_trades:
        capital *= 1 + (trade.get("pnl_pct", 0.0) / 100.0)
        equity[trade["exit_date"]] = round(capital, 2)

    if combined_trades:
        oos_metrics = compute_metrics(
            equity_curve=equity,
            trade_log=combined_trades,
            initial_capital=initial_capital,
        )
    else:
        oos_metrics = {
            "sharpe_ratio": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": 0,
        }

    is_sharpes  = [w["in_sample_sharpe"] for w in windows]
    oos_sharpes = [w["oos_sharpe"] for w in windows]

    avg_is  = float(np.mean(is_sharpes))  if is_sharpes  else 0.0
    avg_oos = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
    gap     = avg_is - avg_oos

    # Count ADVERSE windows (OOS Sharpe < 0)
    n_adverse = sum(1 for s in oos_sharpes if s < 0)

    # Trust verdict mirrors what run_walk_forward MCP tool does
    if gap < 0.3:
        trust_verdict = "TRUSTWORTHY"
    elif gap < 0.6:
        trust_verdict = "BORDERLINE"
    else:
        trust_verdict = "LIKELY_OVERFIT"

    return {
        "n_windows": len(windows),
        "n_adverse": n_adverse,
        "avg_in_sample_sharpe": avg_is,
        "mean_in_sample_sharpe": avg_is,   # backwards compat alias
        "avg_oos_sharpe": avg_oos,
        "mean_oos_sharpe": avg_oos,         # backwards compat alias
        "stitched_oos_sharpe": oos_metrics.get("sharpe_ratio", 0.0),
        "stitched_oos_total_return_pct": oos_metrics.get("total_return_pct", 0.0),
        "stitched_oos_max_drawdown_pct": oos_metrics.get("max_drawdown_pct", 0.0),
        "stitched_oos_total_trades": oos_metrics.get("total_trades", 0),
        "overfit_gap": gap,
        "trust_verdict": trust_verdict,
    }
