from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ibkr_trading_agent.broker.ibkr_client import IBKRClient
from ibkr_trading_agent.config import Settings
from ibkr_trading_agent.execution.order_service import OrderService
from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService
from ibkr_trading_agent.portfolio.position_sizing import PositionSizer
from ibkr_trading_agent.risk.manager import RiskLimits, RiskManager

logger = logging.getLogger(__name__)


class TradingApplication:
    """Top-level wiring: broker ↔ portfolio ↔ risk ↔ order service."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._broker = IBKRClient(
            host=settings.ibkr_host,
            port=settings.ibkr_port,
            client_id=settings.ibkr_client_id,
        )
        self._portfolio = PortfolioService(
            broker=self._broker,
            starting_cash=settings.portfolio_starting_cash,
        )
        limits = RiskLimits(
            max_order_notional=settings.risk_max_order_notional,
            max_position_notional=settings.risk_max_position_notional,
            max_daily_loss=settings.risk_max_daily_loss,
            max_gross_leverage=settings.risk_max_gross_leverage,
            max_concentration_pct=settings.risk_max_concentration_pct,
            kill_switch_enabled=settings.risk_enable_kill_switch,
        )
        self._risk = RiskManager(limits, portfolio=self._portfolio)
        self._sizer = PositionSizer(settings.sizing, portfolio=self._portfolio)
        self._order_service = OrderService(self._broker, self._risk)

    @property
    def portfolio(self) -> PortfolioService:
        return self._portfolio

    @property
    def sizer(self) -> PositionSizer:
        return self._sizer

    def connect(self) -> None:
        self._broker.connect()
        self._portfolio.refresh_from_broker()

    def disconnect(self) -> None:
        self._broker.disconnect()

    def submit_order(self, order: OrderRequest):
        trade = self._order_service.submit_order(order)
        ref = order.limit_price if order.order_type == "LIMIT" else order.reference_price
        if ref and ref > 0:
            self._portfolio.apply_fill(order.symbol, order.side, order.quantity, ref)
        return trade

    def save_portfolio_snapshot(self, path: Path) -> None:
        self._portfolio.save_snapshot(path)
