"""
adapters.py — bridges between the four pipeline stages.

The four stages were developed independently and don't speak each other's
data formats out of the box. This module translates between them.

Bridges implemented:

    research StrategyReport (free-text)  →  strategy SignalPackage (numeric grid)
        Best-effort: picks the highest-priority strategy from the report,
        derives a signal column name and a default search grid. Conservative
        fallback if the report is missing/unparseable.

    strategy BacktestReport (trade_log)  →  execution OrderRequest list
        For each symbol with trades, takes the most recent trade and emits
        a corresponding paper order (BUY at the entry_price reference).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class OrderIntent:
    """Minimal shape consumed by execution/ — independent of ib-insync types
    so this module can be imported without IBKR dependencies installed."""

    symbol: str
    side: str          # "BUY" or "SELL"
    quantity: int
    reference_price: float
    rationale: str = ""

    def to_cli_args(self) -> List[str]:
        """Args for `python -m ibkr_trading_agent.cli`."""
        return [
            self.side.lower(),
            self.symbol,
            str(self.quantity),
            "--order-type", "market",
            "--reference-price", f"{self.reference_price:.4f}",
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "reference_price": self.reference_price,
            "rationale": self.rationale,
        }


def backtest_report_to_orders(
    report_path: Path,
    default_quantity: int = 10,
    max_orders: int = 5,
) -> List[OrderIntent]:
    """
    Read a strategy/backtest_report.json and emit one paper order per symbol
    based on the most recent trade in the trade_log.

    Convention: the strategy is currently long-only (template_name =
    'threshold_momentum'), so every emitted order is BUY. The reference_price
    is the most recent trade's entry_price.
    """
    if not report_path.exists():
        raise FileNotFoundError(f"Backtest report not found: {report_path}")

    with report_path.open() as fh:
        report = json.load(fh)

    trade_log: List[Dict[str, Any]] = report.get("trade_log", [])
    if not trade_log:
        return []

    # Group trades by symbol, take the most recent (last in chronological list)
    most_recent: Dict[str, Dict[str, Any]] = {}
    for trade in trade_log:
        sym = trade.get("symbol")
        if not sym:
            continue
        prev = most_recent.get(sym)
        if prev is None or trade.get("entry_date", "") >= prev.get("entry_date", ""):
            most_recent[sym] = trade

    orders: List[OrderIntent] = []
    template_name = report.get("strategy_spec", {}).get("template_name", "unknown")
    sharpe = report.get("strategy_spec", {}).get("sharpe_ratio", float("nan"))

    for sym, trade in list(most_recent.items())[:max_orders]:
        side = "BUY" if trade.get("direction", "long") == "long" else "SELL"
        ref_price = float(trade.get("entry_price", 0.0))
        if ref_price <= 0:
            continue
        rationale = (
            f"Latest signal from template={template_name} "
            f"(backtest Sharpe={sharpe:.3f}, last trade {trade.get('entry_date')}→"
            f"{trade.get('exit_date')}, pnl={trade.get('pnl_pct')}%)"
        )
        orders.append(
            OrderIntent(
                symbol=sym,
                side=side,
                quantity=default_quantity,
                reference_price=ref_price,
                rationale=rationale,
            )
        )

    return orders


def research_report_to_signal_package(
    research_output: Optional[Path],
    available_columns: List[str],
) -> Optional[Dict[str, Any]]:
    """
    Best-effort conversion of a research strategy_report.md/json into a
    strategy/signal_package.json shape.

    The Research stage outputs prose strategy descriptions, not numeric
    parameter grids, so this is heuristic:
      - Pick a signal column name from `available_columns` that matches the
        first strategy's hypothesis keywords (e.g. 'volatility', 'momentum').
      - Use a default parameter grid centered on common values.

    Returns None if no usable mapping can be derived; the caller should fall
    back to strategy/examples/signal_package.json.
    """
    if research_output is None or not research_output.exists():
        return None

    keywords_to_column = {
        "momentum": ["momentum_5d", "momentum", "returns_5d", "returns"],
        "volatility": ["volatility", "realized_vol", "atr"],
        "volume": ["volume_imbalance", "signed_volume", "volume"],
        "trade_intensity": ["trade_intensity", "trades"],
    }

    text = research_output.read_text().lower()
    chosen_column: Optional[str] = None
    for kw, candidates in keywords_to_column.items():
        if kw in text:
            for c in candidates:
                if c in available_columns:
                    chosen_column = c
                    break
            if chosen_column:
                break

    if chosen_column is None:
        return None

    return {
        "signal_column": chosen_column,
        "entry_threshold_values": [0.005, 0.01, 0.02],
        "exit_threshold_values": [0.0, 0.005],
        "holding_period_values": [5, 10, 20],
        "stop_loss_values": [0.03, 0.05, None],
        "take_profit_values": [0.05, 0.10, None],
    }
