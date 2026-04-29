from __future__ import annotations

from ib_insync import LimitOrder, MarketOrder, Trade

from ibkr_trading_agent.broker.ibkr_client import IBKRClient
from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.risk.manager import RiskManager


class OrderService:
    def __init__(self, broker: IBKRClient, risk_manager: RiskManager) -> None:
        self._broker = broker
        self._risk_manager = risk_manager

    def submit_order(self, order: OrderRequest) -> Trade:
        decision = self._risk_manager.evaluate(order)
        if not decision.approved:
            raise ValueError(decision.reason)

        contract = self._broker.stock_contract(order.symbol)
        ib_order = self._build_ib_order(order)
        return self._broker.ib.placeOrder(contract, ib_order)

    def _build_ib_order(self, order: OrderRequest):
        if order.order_type == "LIMIT":
            if order.limit_price is None:
                raise ValueError("Limit price is required for limit orders.")
            return LimitOrder(order.side, order.quantity, order.limit_price)

        return MarketOrder(order.side, order.quantity)
