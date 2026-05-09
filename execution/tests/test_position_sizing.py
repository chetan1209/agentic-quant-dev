import pytest

from ibkr_trading_agent.models import SizingConfig
from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService
from ibkr_trading_agent.portfolio.position_sizing import PositionSizer


def test_fixed_quantity_returns_configured_value():
    sizer = PositionSizer(SizingConfig(mode="fixed_quantity", fixed_quantity=42))
    assert sizer.size("AAPL", "BUY", 200.0) == 42


def test_fixed_notional_floors_to_int_shares():
    sizer = PositionSizer(SizingConfig(mode="fixed_notional", fixed_notional=5_000))
    assert sizer.size("AAPL", "BUY", 200.0) == 25
    assert sizer.size("AAPL", "BUY", 333.0) == 15


def test_equal_risk_uses_portfolio_equity():
    pf = PortfolioService(starting_cash=100_000)
    cfg = SizingConfig(mode="equal_risk", risk_per_trade_pct=0.005, default_vol_pct=0.02)
    sizer = PositionSizer(cfg, portfolio=pf)
    qty = sizer.size("AAPL", "BUY", reference_price=200.0)
    assert qty == 125


def test_equal_risk_respects_explicit_vol_estimate():
    pf = PortfolioService(starting_cash=100_000)
    cfg = SizingConfig(mode="equal_risk", risk_per_trade_pct=0.005, default_vol_pct=0.02)
    sizer = PositionSizer(cfg, portfolio=pf)
    qty = sizer.size("AAPL", "BUY", reference_price=200.0, vol_estimate=0.04)
    assert qty == 62


def test_min_quantity_enforced():
    cfg = SizingConfig(mode="fixed_notional", fixed_notional=10, min_quantity=3)
    sizer = PositionSizer(cfg)
    assert sizer.size("AAPL", "BUY", reference_price=200.0) == 3


def test_zero_price_rejected():
    sizer = PositionSizer(SizingConfig())
    with pytest.raises(ValueError):
        sizer.size("AAPL", "BUY", reference_price=0.0)
