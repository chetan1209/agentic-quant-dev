from __future__ import annotations

from ibkr_trading_agent.broker.ibkr_client import IBKRClient
from ibkr_trading_agent.config import Settings
from ibkr_trading_agent.execution.order_service import OrderService
from ibkr_trading_agent.models import OrderRequest
from ibkr_trading_agent.risk.manager import RiskLimits, RiskManager


class TradingApplication:
    def __init__(self, settings: Settings) -> None:
        limits = RiskLimits(
            max_order_notional=settings.risk_max_order_notional,
            max_position_notional=settings.risk_max_position_notional,
            max_daily_loss=settings.risk_max_daily_loss,
            kill_switch_enabled=settings.risk_enable_kill_switch,
        )
        self._broker = IBKRClient(
            host=settings.ibkr_host,
            port=settings.ibkr_port,
            client_id=settings.ibkr_client_id,
        )
        self._order_service = OrderService(self._broker, RiskManager(limits))

    def connect(self) -> None:
        self._broker.connect()

    def disconnect(self) -> None:
        self._broker.disconnect()

    def submit_order(self, order: OrderRequest):
        return self._order_service.submit_order(order)
