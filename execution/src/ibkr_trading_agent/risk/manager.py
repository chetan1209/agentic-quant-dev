from __future__ import annotations

from dataclasses import dataclass

from ibkr_trading_agent.models import OrderRequest, RiskDecision


@dataclass(slots=True)
class RiskLimits:
    max_order_notional: float
    max_position_notional: float
    max_daily_loss: float
    kill_switch_enabled: bool = True


class RiskManager:
    def __init__(self, limits: RiskLimits) -> None:
        self._limits = limits

    def evaluate(self, order: OrderRequest, realized_daily_pnl: float = 0.0) -> RiskDecision:
        if not self._limits.kill_switch_enabled:
            return RiskDecision(False, "Trading blocked by kill switch.")

        if order.quantity <= 0:
            return RiskDecision(False, "Quantity must be positive.")

        price = order.limit_price if order.order_type == "LIMIT" else order.reference_price
        if price is None or price <= 0:
            return RiskDecision(False, "A positive price reference is required for risk checks.")

        order_notional = order.quantity * price
        if order_notional > self._limits.max_order_notional:
            return RiskDecision(False, "Order notional exceeds configured limit.")

        signed_quantity = order.quantity if order.side == "BUY" else -order.quantity
        resulting_position = order.current_position_quantity + signed_quantity
        resulting_notional = abs(resulting_position) * price
        if resulting_notional > self._limits.max_position_notional:
            return RiskDecision(False, "Resulting position exceeds configured limit.")

        if realized_daily_pnl <= -abs(self._limits.max_daily_loss):
            return RiskDecision(False, "Daily loss limit breached.")

        return RiskDecision(True, "Order approved.")
