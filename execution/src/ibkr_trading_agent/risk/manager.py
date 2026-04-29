from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ibkr_trading_agent.models import OrderRequest, RiskDecision
from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService


@dataclass(slots=True)
class RiskLimits:
    max_order_notional: float
    max_position_notional: float
    max_daily_loss: float
    max_gross_leverage: float = 2.0
    max_concentration_pct: float = 0.25
    kill_switch_enabled: bool = True


class RiskManager:
    """Pre-trade risk gate.

    Per-order checks (always applied):
      - kill switch
      - positive quantity
      - price reference present
      - order notional under ``max_order_notional``
      - resulting single-symbol notional under ``max_position_notional``
      - realized daily P&L above ``-max_daily_loss``

    Portfolio-level checks (only when a ``PortfolioService`` is attached):
      - resulting concentration in symbol under ``max_concentration_pct`` of equity
      - resulting gross leverage under ``max_gross_leverage``
      - daily P&L pulled from the portfolio (rather than a caller-supplied default)
      - ``current_position_quantity`` overridden by the portfolio's tracked quantity
    """

    def __init__(
        self,
        limits: RiskLimits,
        portfolio: Optional[PortfolioService] = None,
    ) -> None:
        self._limits = limits
        self._portfolio = portfolio

    def evaluate(
        self,
        order: OrderRequest,
        realized_daily_pnl: Optional[float] = None,
    ) -> RiskDecision:
        if not self._limits.kill_switch_enabled:
            return RiskDecision(False, "Trading blocked by kill switch.")

        if order.quantity <= 0:
            return RiskDecision(False, "Quantity must be positive.")

        price = order.limit_price if order.order_type == "LIMIT" else order.reference_price
        if price is None or price <= 0:
            return RiskDecision(False, "A positive price reference is required for risk checks.")

        order_notional = order.quantity * price
        if order_notional > self._limits.max_order_notional:
            return RiskDecision(
                False,
                f"Order notional ${order_notional:,.0f} exceeds max ${self._limits.max_order_notional:,.0f}.",
            )

        current_qty = (
            self._portfolio.get_position_quantity(order.symbol)
            if self._portfolio is not None
            else order.current_position_quantity
        )
        signed_quantity = order.quantity if order.side == "BUY" else -order.quantity
        resulting_position = current_qty + signed_quantity
        resulting_notional = abs(resulting_position) * price
        if resulting_notional > self._limits.max_position_notional:
            return RiskDecision(
                False,
                f"Resulting {order.symbol} position notional ${resulting_notional:,.0f} "
                f"exceeds max ${self._limits.max_position_notional:,.0f}.",
            )

        if realized_daily_pnl is None:
            realized_daily_pnl = (
                self._portfolio.realized_daily_pnl if self._portfolio is not None else 0.0
            )
        if realized_daily_pnl <= -abs(self._limits.max_daily_loss):
            return RiskDecision(
                False,
                f"Daily loss ${realized_daily_pnl:,.0f} breaches limit "
                f"${self._limits.max_daily_loss:,.0f}.",
            )

        if self._portfolio is not None:
            snap = self._portfolio.snapshot()
            equity = snap.equity
            if equity > 0:
                if resulting_notional / equity > self._limits.max_concentration_pct:
                    return RiskDecision(
                        False,
                        f"Concentration in {order.symbol} would be "
                        f"{resulting_notional / equity:.1%}, exceeds limit "
                        f"{self._limits.max_concentration_pct:.1%}.",
                    )

                existing_symbol_notional = (
                    abs(snap.positions[order.symbol].market_value)
                    if order.symbol in snap.positions
                    else 0.0
                )
                projected_gross = (
                    snap.gross_exposure - existing_symbol_notional + resulting_notional
                )
                if projected_gross / equity > self._limits.max_gross_leverage:
                    return RiskDecision(
                        False,
                        f"Gross leverage would be {projected_gross / equity:.2f}x, "
                        f"exceeds limit {self._limits.max_gross_leverage:.2f}x.",
                    )

        return RiskDecision(True, "Order approved.")
