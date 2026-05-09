from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService
from ibkr_trading_agent.risk.manager import RiskLimits, RiskManager


def build_limits(**overrides) -> RiskLimits:
    base = dict(
        max_order_notional=25_000,
        max_position_notional=100_000,
        max_daily_loss=2_000,
        max_gross_leverage=2.0,
        max_concentration_pct=0.25,
        kill_switch_enabled=True,
    )
    base.update(overrides)
    return RiskLimits(**base)


def test_rejects_non_positive_quantity():
    mgr = RiskManager(build_limits())
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 0, reference_price=200))
    assert not decision.approved


def test_rejects_large_order_notional():
    mgr = RiskManager(build_limits())
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 1000, reference_price=100))
    assert not decision.approved


def test_rejects_position_limit_breach():
    mgr = RiskManager(build_limits())
    decision = mgr.evaluate(
        OrderRequest("AAPL", "BUY", 600, reference_price=200, current_position_quantity=100)
    )
    assert not decision.approved


def test_approves_valid_order():
    mgr = RiskManager(build_limits())
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 10, reference_price=200))
    assert decision.approved


def test_kill_switch_blocks_all():
    mgr = RiskManager(build_limits(kill_switch_enabled=False))
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 10, reference_price=200))
    assert not decision.approved
    assert "kill switch" in decision.reason.lower()


def test_uses_portfolio_position_over_request_field():
    pf = PortfolioService(starting_cash=100_000)
    pf.apply_fill("AAPL", "BUY", 400, 200.0)
    mgr = RiskManager(build_limits(), portfolio=pf)
    decision = mgr.evaluate(
        OrderRequest("AAPL", "BUY", 200, reference_price=200, current_position_quantity=0)
    )
    assert not decision.approved


def test_concentration_limit_enforced():
    pf = PortfolioService(starting_cash=100_000)
    mgr = RiskManager(build_limits(max_concentration_pct=0.20), portfolio=pf)
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 120, reference_price=200))
    assert not decision.approved
    assert "concentration" in decision.reason.lower()


def test_gross_leverage_limit_enforced():
    pf = PortfolioService(starting_cash=10_000)
    pf.apply_fill("MSFT", "BUY", 80, 200.0)
    pf.update_market_price("MSFT", 200.0)
    mgr = RiskManager(
        build_limits(
            max_gross_leverage=2.0,
            max_concentration_pct=10.0,
            max_position_notional=1_000_000,
        ),
        portfolio=pf,
    )
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 30, reference_price=200))
    assert not decision.approved
    assert "leverage" in decision.reason.lower()


def test_portfolio_realized_pnl_blocks_after_loss():
    pf = PortfolioService(starting_cash=100_000)
    pf.apply_fill("AAPL", "BUY", 100, 200.0)
    pf.apply_fill("AAPL", "SELL", 100, 175.0)
    mgr = RiskManager(build_limits(max_daily_loss=2_000), portfolio=pf)
    decision = mgr.evaluate(OrderRequest("AAPL", "BUY", 5, reference_price=200))
    assert not decision.approved
    assert "daily loss" in decision.reason.lower()
