from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.risk.manager import RiskLimits, RiskManager


def build_manager() -> RiskManager:
    return RiskManager(
        RiskLimits(
            max_order_notional=25_000,
            max_position_notional=100_000,
            max_daily_loss=2_000,
            kill_switch_enabled=True,
        )
    )


def test_rejects_non_positive_quantity() -> None:
    manager = build_manager()
    decision = manager.evaluate(
        OrderRequest(symbol="AAPL", side="BUY", quantity=0, reference_price=200)
    )
    assert not decision.approved


def test_rejects_large_order_notional() -> None:
    manager = build_manager()
    decision = manager.evaluate(
        OrderRequest(symbol="AAPL", side="BUY", quantity=1000, reference_price=100)
    )
    assert not decision.approved


def test_rejects_position_limit_breach() -> None:
    manager = build_manager()
    decision = manager.evaluate(
        OrderRequest(
            symbol="AAPL",
            side="BUY",
            quantity=600,
            reference_price=200,
            current_position_quantity=100,
        )
    )
    assert not decision.approved


def test_approves_valid_order() -> None:
    manager = build_manager()
    decision = manager.evaluate(
        OrderRequest(symbol="AAPL", side="BUY", quantity=10, reference_price=200)
    )
    assert decision.approved
