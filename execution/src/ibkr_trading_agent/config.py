from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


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
    risk_enable_kill_switch: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            ibkr_host=os.getenv("IBKR_HOST", cls.ibkr_host),
            ibkr_port=int(os.getenv("IBKR_PORT", cls.ibkr_port)),
            ibkr_client_id=int(os.getenv("IBKR_CLIENT_ID", cls.ibkr_client_id)),
            ibkr_account=os.getenv("IBKR_ACCOUNT", cls.ibkr_account),
            risk_max_order_notional=float(
                os.getenv("RISK_MAX_ORDER_NOTIONAL", cls.risk_max_order_notional)
            ),
            risk_max_position_notional=float(
                os.getenv(
                    "RISK_MAX_POSITION_NOTIONAL",
                    cls.risk_max_position_notional,
                )
            ),
            risk_max_daily_loss=float(
                os.getenv("RISK_MAX_DAILY_LOSS", cls.risk_max_daily_loss)
            ),
            risk_enable_kill_switch=_get_bool("RISK_ENABLE_KILL_SWITCH", True),
        )
