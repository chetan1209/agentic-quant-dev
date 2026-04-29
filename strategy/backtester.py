"""
backtester.py
-------------
Runs a backtest for a single parameter set on the full multi-symbol dataset.

The backtester:
1. Splits the DataFrame by symbol.
2. Runs the strategy template on each symbol independently.
3. Aggregates all trades into a unified trade log.
4. Constructs a daily equity curve by simulating the portfolio.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from models import Constraints
from templates import BaseTemplate

logger = logging.getLogger(__name__)


def run_backtest(
    df: pd.DataFrame,
    template: BaseTemplate,
    params: Dict[str, Any],
    constraints: Constraints,
    dataset_config: Any,  # DatasetConfig – avoid circular import
) -> Dict[str, Any]:
    """
    Execute a complete backtest for one parameter combination.

    Parameters
    ----------
    df : pd.DataFrame
        Full multi-symbol dataset loaded by ``data_loader.load_dataset``.
    template : BaseTemplate
        Instantiated strategy template.
    params : dict
        Parameter dictionary for the template (entry_threshold, etc.).
    constraints : Constraints
        Portfolio constraints (capital, position size, etc.).
    dataset_config : DatasetConfig
        Column name metadata.

    Returns
    -------
    dict with keys:
        ``trade_log``   – list of trade dicts
        ``equity_curve``– {date_str: portfolio_value}
        ``params``      – the parameter dict used
    """
    date_col = dataset_config.date_column
    symbol_col = dataset_config.symbol_column
    price_col = dataset_config.price_column
    signal_col = params.get("signal_column", "signal")  # injected by evaluator

    trade_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Per-symbol signal generation
    # ------------------------------------------------------------------ #
    all_symbol_dfs: List[pd.DataFrame] = []

    symbols = sorted(df[symbol_col].unique()) if symbol_col in df.columns else ["ASSET"]

    for sym in symbols:
        sym_df = df[df[symbol_col] == sym].copy() if symbol_col in df.columns else df.copy()
        sym_df = sym_df.sort_values(date_col).reset_index(drop=True)

        try:
            sym_df = template.generate_signals(
                sym_df, params, signal_col, price_col
            )
        except Exception as exc:
            logger.warning("Signal generation failed for %s: %s", sym, exc)
            sym_df["action"] = "hold"

        sym_df["_symbol"] = sym
        all_symbol_dfs.append(sym_df)

    signals_df = pd.concat(all_symbol_dfs, ignore_index=True)
    signals_df = signals_df.sort_values([date_col, "_symbol"]).reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # Trade log construction (per-symbol)
    # ------------------------------------------------------------------ #
    for sym in symbols:
        sym_df = signals_df[signals_df["_symbol"] == sym].reset_index(drop=True)
        _extract_trades(sym_df, sym, date_col, price_col, trade_log)

    # ------------------------------------------------------------------ #
    # Equity curve construction (daily portfolio value)
    # ------------------------------------------------------------------ #
    equity_curve = _build_equity_curve(
        trade_log=trade_log,
        df=signals_df,
        date_col=date_col,
        initial_capital=constraints.initial_capital,
        position_size_pct=constraints.position_size_pct,
    )

    return {
        "trade_log": trade_log,
        "equity_curve": equity_curve,
        "params": params,
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract_trades(
    sym_df: pd.DataFrame,
    symbol: str,
    date_col: str,
    price_col: str,
    trade_log: List[Dict[str, Any]],
) -> None:
    """Parse action labels into closed-trade records and append to trade_log."""
    in_position = False
    entry_date = None
    entry_price = 0.0

    for _, row in sym_df.iterrows():
        action = row.get("action", "hold")
        price = row[price_col]
        date = row[date_col]

        if np.isnan(float(price)):
            continue

        if action == "enter" and not in_position:
            in_position = True
            entry_date = date
            entry_price = float(price)

        elif action == "exit" and in_position:
            exit_price = float(price)
            pnl_pct = (exit_price - entry_price) / entry_price if entry_price else 0.0
            trade_log.append(
                {
                    "symbol": symbol,
                    "entry_date": str(entry_date.date()) if hasattr(entry_date, "date") else str(entry_date),
                    "exit_date": str(date.date()) if hasattr(date, "date") else str(date),
                    "entry_price": round(entry_price, 4),
                    "exit_price": round(exit_price, 4),
                    "pnl_pct": round(pnl_pct * 100, 4),
                    "direction": "long",
                }
            )
            in_position = False
            entry_price = 0.0

    # Force-close any position still open at the last bar
    if in_position and not sym_df.empty:
        last = sym_df.iloc[-1]
        exit_price = float(last[price_col])
        exit_date = last[date_col]
        pnl_pct = (exit_price - entry_price) / entry_price if entry_price else 0.0
        trade_log.append(
            {
                "symbol": symbol,
                "entry_date": str(entry_date.date()) if hasattr(entry_date, "date") else str(entry_date),
                "exit_date": str(exit_date.date()) if hasattr(exit_date, "date") else str(exit_date),
                "entry_price": round(entry_price, 4),
                "exit_price": round(exit_price, 4),
                "pnl_pct": round(pnl_pct * 100, 4),
                "direction": "long",
                "note": "forced_close_eod",
            }
        )


def _build_equity_curve(
    trade_log: List[Dict[str, Any]],
    df: pd.DataFrame,
    date_col: str,
    initial_capital: float,
    position_size_pct: float,
) -> Dict[str, float]:
    """
    Build a date-indexed equity curve from the trade log.

    We use a simplified sequential approach: each trade applies its PnL
    fraction to ``position_size_pct * current_capital``.  Trades are
    applied in chronological order by exit date.
    """
    capital = initial_capital

    dated_trades = sorted(trade_log, key=lambda t: t["exit_date"])

    # Map exit_date → cumulative capital after that trade
    date_capital: Dict[str, float] = {}
    for trade in dated_trades:
        position_value = capital * position_size_pct
        pnl_dollar = position_value * (trade["pnl_pct"] / 100.0)
        capital += pnl_dollar
        date_capital[trade["exit_date"]] = round(capital, 2)

    if not date_capital:
        # No trades → flat equity
        all_dates = sorted(df[date_col].dt.date.astype(str).unique())
        return {d: round(initial_capital, 2) for d in all_dates}

    # Fill in every calendar date between first trade date and last
    all_dates = sorted(df[date_col].dt.date.astype(str).unique())
    curve: Dict[str, float] = {}
    current_val = initial_capital
    for d in all_dates:
        if d in date_capital:
            current_val = date_capital[d]
        curve[d] = current_val

    return curve
