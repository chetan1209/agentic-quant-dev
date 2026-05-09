"""
metrics.py
----------
Performance metric calculations for Strategy Builder Agent backtests.

All maths is implemented using plain NumPy — no external finance libraries
required.  Functions accept raw equity curves (as dicts or arrays) and
trade logs (as lists of dicts).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np


TRADING_DAYS_PER_YEAR = 252


def compute_metrics(
    equity_curve: Dict[str, float],
    trade_log: List[Dict[str, Any]],
    initial_capital: float = 100_000.0,
) -> Dict[str, Any]:
    """
    Compute a comprehensive set of performance metrics.

    Parameters
    ----------
    equity_curve : dict
        Date-string → portfolio value mapping produced by the backtester.
    trade_log : list of dict
        Closed trade records with at minimum a ``pnl_pct`` key.
    initial_capital : float
        Starting portfolio value used to compute absolute PnL.

    Returns
    -------
    dict with the following keys:
        - ``total_return_pct``
        - ``cagr_pct``
        - ``sharpe_ratio``
        - ``max_drawdown_pct``
        - ``win_rate_pct``
        - ``total_trades``
        - ``winning_trades``
        - ``losing_trades``
        - ``avg_trade_pnl_pct``
        - ``best_trade_pnl_pct``
        - ``worst_trade_pnl_pct``
        - ``total_pnl_dollar``
        - ``final_portfolio_value``
    """
    values = np.array(list(equity_curve.values()), dtype=float)
    n_days = len(values)

    final_value = float(values[-1]) if n_days > 0 else initial_capital

    # ------------------------------------------------------------------ #
    # Total return
    # ------------------------------------------------------------------ #
    total_return_pct = (
        (final_value - initial_capital) / initial_capital * 100.0
        if initial_capital > 0
        else 0.0
    )

    # ------------------------------------------------------------------ #
    # CAGR
    # ------------------------------------------------------------------ #
    cagr_pct = _cagr(initial_capital, final_value, n_days)

    # ------------------------------------------------------------------ #
    # Trade-level Sharpe (more meaningful than daily for discrete strategies)
    # Sharpe is computed from per-trade percentage PnL, annualised by the
    # average number of trades per year implied by the backtest duration.
    # ------------------------------------------------------------------ #
    pnls_for_sharpe = [t["pnl_pct"] / 100.0 for t in trade_log]
    years = max(n_days / 252.0, 1e-6)
    trades_per_year = len(pnls_for_sharpe) / years
    sharpe = _sharpe_ratio_from_trades(pnls_for_sharpe, trades_per_year)

    # ------------------------------------------------------------------ #
    # Max drawdown (from equity curve)
    # ------------------------------------------------------------------ #
    max_dd_pct = _max_drawdown(values)

    # ------------------------------------------------------------------ #
    # Trade-level stats
    # ------------------------------------------------------------------ #
    pnls = [t["pnl_pct"] for t in trade_log]
    total_trades = len(pnls)
    winning = [p for p in pnls if p > 0]
    losing = [p for p in pnls if p <= 0]

    win_rate = (len(winning) / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_pnl = float(np.mean(pnls)) if pnls else 0.0
    best_trade = float(max(pnls)) if pnls else 0.0
    worst_trade = float(min(pnls)) if pnls else 0.0

    return {
        "total_return_pct": round(total_return_pct, 4),
        "cagr_pct": round(cagr_pct, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "win_rate_pct": round(win_rate, 4),
        "total_trades": total_trades,
        "winning_trades": len(winning),
        "losing_trades": len(losing),
        "avg_trade_pnl_pct": round(avg_pnl, 4),
        "best_trade_pnl_pct": round(best_trade, 4),
        "worst_trade_pnl_pct": round(worst_trade, 4),
        "total_pnl_dollar": round(final_value - initial_capital, 2),
        "final_portfolio_value": round(final_value, 2),
    }


# ---------------------------------------------------------------------------
# Individual metric functions (public so they can be unit tested)
# ---------------------------------------------------------------------------

def sharpe_ratio(equity_values: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """
    Annualised Sharpe ratio from a sequence of portfolio values.

    Parameters
    ----------
    equity_values : np.ndarray
        Chronologically ordered portfolio values.
    risk_free_rate : float
        Daily risk-free rate (default 0).

    Returns
    -------
    float
        Annualised Sharpe ratio. Returns 0.0 if insufficient data.
    """
    return _sharpe_ratio(equity_values, risk_free_rate)


def max_drawdown(equity_values: np.ndarray) -> float:
    """
    Maximum peak-to-trough drawdown as a positive percentage.

    Parameters
    ----------
    equity_values : np.ndarray
        Chronologically ordered portfolio values.

    Returns
    -------
    float
        Maximum drawdown in percent (e.g., 15.3 means 15.3 % drawdown).
    """
    return _max_drawdown(equity_values)


def cagr(initial: float, final: float, n_days: int) -> float:
    """
    Compound Annual Growth Rate.

    Parameters
    ----------
    initial : float
        Starting portfolio value.
    final : float
        Ending portfolio value.
    n_days : int
        Number of calendar days in the backtest period.

    Returns
    -------
    float
        CAGR in percent. Returns 0.0 if inputs are invalid.
    """
    return _cagr(initial, final, n_days)


def win_rate(trade_pnls: List[float]) -> float:
    """
    Fraction of trades that were profitable, as a percentage.

    Parameters
    ----------
    trade_pnls : list of float
        Per-trade PnL percentages.

    Returns
    -------
    float
        Win rate in percent.
    """
    if not trade_pnls:
        return 0.0
    winners = sum(1 for p in trade_pnls if p > 0)
    return winners / len(trade_pnls) * 100.0


# ---------------------------------------------------------------------------
# Private implementations
# ---------------------------------------------------------------------------

def _sharpe_ratio_from_trades(
    trade_returns: List[float],
    trades_per_year: float,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Compute annualised Sharpe ratio from per-trade fractional returns.

    Annualisation factor = sqrt(trades_per_year), which is correct when
    returns are measured per-trade rather than per calendar day.
    """
    if len(trade_returns) < 2:
        return 0.0
    arr = np.array(trade_returns, dtype=float)
    excess = arr - risk_free_rate / max(trades_per_year, 1)
    std = float(np.std(excess, ddof=1))
    if std == 0:
        return 0.0
    mean_excess = float(np.mean(excess))
    return float(mean_excess / std * math.sqrt(max(trades_per_year, 1)))


def _sharpe_ratio(values: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Annualised Sharpe from a daily equity curve (used for the public API)."""
    if len(values) < 2:
        return 0.0
    daily_returns = np.diff(values) / values[:-1]
    excess = daily_returns - risk_free_rate
    std = float(np.std(excess, ddof=1))
    if std == 0:
        return 0.0
    mean_excess = float(np.mean(excess))
    return float(mean_excess / std * math.sqrt(TRADING_DAYS_PER_YEAR))


def _max_drawdown(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    peak = np.maximum.accumulate(values)
    drawdown = (values - peak) / np.where(peak != 0, peak, 1)
    return float(abs(drawdown.min()) * 100.0)


def _cagr(initial: float, final: float, n_days: int) -> float:
    if initial <= 0 or n_days <= 0:
        return 0.0
    years = n_days / 365.0
    if years == 0:
        return 0.0
    try:
        return ((final / initial) ** (1.0 / years) - 1.0) * 100.0
    except (ValueError, ZeroDivisionError):
        return 0.0
