from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService


def test_starts_empty_with_cash():
    svc = PortfolioService(starting_cash=50_000)
    snap = svc.snapshot()
    assert snap.cash == 50_000
    assert snap.equity == 50_000
    assert snap.positions == {}
    assert snap.realized_daily_pnl == 0.0


def test_open_long_position_updates_cash_and_avg_cost():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    assert svc.get_position_quantity("AAPL") == 10
    snap = svc.snapshot()
    assert snap.cash == 48_000.0
    assert snap.positions["AAPL"].avg_cost == 200.0
    assert snap.realized_daily_pnl == 0.0


def test_add_to_long_position_weights_avg_cost():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    svc.apply_fill("AAPL", "BUY", 10, 220.0)
    assert svc.get_position_quantity("AAPL") == 20
    assert svc.snapshot().positions["AAPL"].avg_cost == 210.0


def test_close_long_realizes_pnl():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    realized = svc.apply_fill("AAPL", "SELL", 10, 220.0)
    assert realized == 200.0
    assert svc.get_position_quantity("AAPL") == 0
    assert svc.realized_daily_pnl == 200.0
    assert svc.cash == 50_000 - 2000 + 2200


def test_partial_close_long_keeps_avg_cost():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    svc.apply_fill("AAPL", "SELL", 4, 220.0)
    pos = svc.snapshot().positions["AAPL"]
    assert pos.quantity == 6
    assert pos.avg_cost == 200.0
    assert svc.realized_daily_pnl == 80.0


def test_flip_long_to_short_realizes_full_close():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    svc.apply_fill("AAPL", "SELL", 15, 220.0)
    pos = svc.snapshot().positions["AAPL"]
    assert pos.quantity == -5
    assert pos.avg_cost == 220.0
    assert svc.realized_daily_pnl == 200.0


def test_market_price_update_does_not_change_avg_cost():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 10, 200.0)
    svc.update_market_price("AAPL", 230.0)
    snap = svc.snapshot()
    assert snap.positions["AAPL"].avg_cost == 200.0
    assert snap.positions["AAPL"].market_price == 230.0
    assert snap.positions["AAPL"].unrealized_pnl == 300.0


def test_gross_leverage_calculated_correctly():
    svc = PortfolioService(starting_cash=50_000)
    svc.apply_fill("AAPL", "BUY", 100, 200.0)
    svc.update_market_price("AAPL", 200.0)
    snap = svc.snapshot()
    assert snap.gross_exposure == 20_000
    assert snap.equity == 50_000
    assert snap.gross_leverage == 0.4
