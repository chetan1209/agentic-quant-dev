from __future__ import annotations

import logging
from typing import List

from ib_insync import LimitOrder, MarketOrder, Order, StopOrder, Trade

from ibkr_trading_agent.broker.ibkr_client import IBKRClient
from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.risk.manager import RiskManager

logger = logging.getLogger(__name__)


class OrderService:
    """Submits orders to IBKR after risk approval.

    Two paths:
      - **Single-leg** (default): one ``MarketOrder`` or ``LimitOrder``.
      - **Bracket** (when ``OrderRequest.is_bracket``): a parent entry order
        plus optional stop-loss and/or take-profit child orders. The parent's
        ``transmit`` flag is held off until the last child is queued so IBKR
        receives the full bracket atomically.
    """

    def __init__(self, broker: IBKRClient, risk_manager: RiskManager) -> None:
        self._broker = broker
        self._risk_manager = risk_manager

    def submit_order(self, order: OrderRequest) -> Trade:
        decision = self._risk_manager.evaluate(order)
        if not decision.approved:
            raise ValueError(decision.reason)

        contract = self._broker.stock_contract(order.symbol)

        if not order.is_bracket:
            ib_order = self._build_single_order(order)
            return self._broker.ib.placeOrder(contract, ib_order)

        parent, children = self._build_bracket_orders(order)
        parent_trade = self._broker.ib.placeOrder(contract, parent)
        for child in children:
            self._broker.ib.placeOrder(contract, child)
        logger.info(
            "Submitted bracket: parent %s qty=%d, stop=%s, target=%s",
            order.side,
            order.quantity,
            order.stop_loss_price(),
            order.take_profit_price(),
        )
        return parent_trade

    def _build_single_order(self, order: OrderRequest) -> Order:
        if order.order_type == "LIMIT":
            if order.limit_price is None:
                raise ValueError("Limit price is required for limit orders.")
            return LimitOrder(order.side, order.quantity, order.limit_price)
        return MarketOrder(order.side, order.quantity)

    def _build_bracket_orders(self, order: OrderRequest) -> tuple[Order, List[Order]]:
        """Build a parent entry order plus stop-loss / take-profit children.

        Children offset the parent — if the parent is a BUY (open long), children
        are SELL closes; if the parent is a SELL (open short), children are BUY
        closes. Both children carry the same quantity as the parent so a single
        fill at either child closes the position; IBKR's OCA group ensures the
        other child cancels.
        """
        if order.reference_price is None or order.reference_price <= 0:
            raise ValueError("Bracket orders require a positive reference_price.")

        parent = self._build_single_order(order)
        parent.orderId = self._broker.ib.client.getReqId()
        parent.transmit = False

        close_side = "SELL" if order.side == "BUY" else "BUY"
        oca_group = f"BRK_{order.symbol}_{parent.orderId}"
        children: List[Order] = []

        sl_price = order.stop_loss_price()
        tp_price = order.take_profit_price()

        last_index = sum(p is not None for p in (sl_price, tp_price)) - 1
        cursor = 0

        if tp_price is not None:
            tp = LimitOrder(close_side, order.quantity, tp_price)
            tp.orderId = self._broker.ib.client.getReqId()
            tp.parentId = parent.orderId
            tp.ocaGroup = oca_group
            tp.ocaType = 1
            tp.transmit = cursor == last_index
            children.append(tp)
            cursor += 1

        if sl_price is not None:
            sl = StopOrder(close_side, order.quantity, sl_price)
            sl.orderId = self._broker.ib.client.getReqId()
            sl.parentId = parent.orderId
            sl.ocaGroup = oca_group
            sl.ocaType = 1
            sl.transmit = cursor == last_index
            children.append(sl)
            cursor += 1

        return parent, children
