from itertools import count
from unittest.mock import MagicMock

from ibkr_trading_agent.execution.order_service import OrderService
from ibkr_trading_agent.models import OrderRequest


class FakeBroker:
    """Test double for IBKRClient: records placeOrder calls without contacting IBKR."""

    def __init__(self) -> None:
        self.placed = []
        self._ids = count(1000)
        ib = MagicMock()
        ib.client.getReqId.side_effect = lambda: next(self._ids)
        ib.placeOrder.side_effect = self._record
        self.ib = ib

    def _record(self, contract, order):
        self.placed.append((contract, order))
        return MagicMock(orderStatus=MagicMock(status="Submitted"))

    def stock_contract(self, symbol):
        return MagicMock(symbol=symbol)


def _approving_risk():
    risk = MagicMock()
    risk.evaluate.return_value = MagicMock(approved=True, reason="ok")
    return risk


def test_single_market_order_placed_when_no_bracket():
    broker = FakeBroker()
    svc = OrderService(broker, _approving_risk())
    svc.submit_order(OrderRequest("AAPL", "BUY", 10, reference_price=200))
    assert len(broker.placed) == 1
    _, order = broker.placed[0]
    assert order.action == "BUY"
    assert order.totalQuantity == 10
    assert order.orderType == "MKT"


def test_bracket_with_both_legs_places_three_orders():
    broker = FakeBroker()
    svc = OrderService(broker, _approving_risk())
    svc.submit_order(
        OrderRequest(
            symbol="AAPL",
            side="BUY",
            quantity=10,
            reference_price=200.0,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
        )
    )
    assert len(broker.placed) == 3
    parent, tp, sl = (o for _, o in broker.placed)

    assert parent.action == "BUY"
    assert parent.transmit is False

    assert tp.action == "SELL"
    assert tp.orderType == "LMT"
    assert tp.lmtPrice == 220.0
    assert tp.parentId == parent.orderId
    assert tp.transmit is False

    assert sl.action == "SELL"
    assert sl.orderType == "STP"
    assert sl.auxPrice == 190.0
    assert sl.parentId == parent.orderId
    assert sl.transmit is True

    assert tp.ocaGroup == sl.ocaGroup


def test_bracket_with_only_stop_loss():
    broker = FakeBroker()
    svc = OrderService(broker, _approving_risk())
    svc.submit_order(
        OrderRequest(
            symbol="AAPL",
            side="BUY",
            quantity=10,
            reference_price=200.0,
            stop_loss_pct=0.05,
        )
    )
    assert len(broker.placed) == 2
    parent, sl = (o for _, o in broker.placed)
    assert sl.orderType == "STP"
    assert sl.auxPrice == 190.0
    assert sl.transmit is True
    assert parent.transmit is False


def test_bracket_short_uses_buy_close_orders():
    broker = FakeBroker()
    svc = OrderService(broker, _approving_risk())
    svc.submit_order(
        OrderRequest(
            symbol="AAPL",
            side="SELL",
            quantity=10,
            reference_price=200.0,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
        )
    )
    parent, tp, sl = (o for _, o in broker.placed)
    assert parent.action == "SELL"
    assert tp.action == "BUY"
    assert tp.lmtPrice == 180.0
    assert sl.action == "BUY"
    assert sl.auxPrice == 210.0
