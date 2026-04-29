from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import cast

from dotenv import load_dotenv

from ibkr_trading_agent.models import SizingConfig, SizingMode


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    ibkr_host: str = "127.0.0.1"
    ibkr_port: int = 7497
    ibkr_client_id: int = 1
    ibkr_account: str = ""

    risk_max_order_notional: float = 25_000.0
    risk_max_position_notional: float = 100_000.0
    risk_max_daily_loss: float = 2_000.0
    risk_max_gross_leverage: float = 2.0
    risk_max_concentration_pct: float = 0.25
    risk_enable_kill_switch: bool = True

    portfolio_starting_cash: float = 100_000.0

    sizing: SizingConfig = field(default_factory=SizingConfig)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        sizing = SizingConfig(
            mode=cast(SizingMode, os.getenv("SIZING_MODE", "fixed_quantity")),
            fixed_quantity=int(os.getenv("SIZING_FIXED_QUANTITY", "10")),
            fixed_notional=float(os.getenv("SIZING_FIXED_NOTIONAL", "5000")),
            risk_per_trade_pct=float(os.getenv("SIZING_RISK_PER_TRADE_PCT", "0.005")),
            default_vol_pct=float(os.getenv("SIZING_DEFAULT_VOL_PCT", "0.02")),
            min_quantity=int(os.getenv("SIZING_MIN_QUANTITY", "1")),
        )
        return cls(
            ibkr_host=os.getenv("IBKR_HOST", "127.0.0.1"),
            ibkr_port=int(os.getenv("IBKR_PORT", "7497")),
            ibkr_client_id=int(os.getenv("IBKR_CLIENT_ID", "1")),
            ibkr_account=os.getenv("IBKR_ACCOUNT", ""),
            risk_max_order_notional=float(os.getenv("RISK_MAX_ORDER_NOTIONAL", "25000")),
            risk_max_position_notional=float(os.getenv("RISK_MAX_POSITION_NOTIONAL", "100000")),
            risk_max_daily_loss=float(os.getenv("RISK_MAX_DAILY_LOSS", "2000")),
            risk_max_gross_leverage=float(os.getenv("RISK_MAX_GROSS_LEVERAGE", "2.0")),
            risk_max_concentration_pct=float(os.getenv("RISK_MAX_CONCENTRATION_PCT", "0.25")),
            risk_enable_kill_switch=_get_bool("RISK_ENABLE_KILL_SWITCH", True),
            portfolio_starting_cash=float(os.getenv("PORTFOLIO_STARTING_CASH", "100000")),
            sizing=sizing,
        )
