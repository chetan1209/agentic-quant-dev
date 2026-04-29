from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Side = Literal["BUY", "SELL"]
OrderType = Literal["MARKET", "LIMIT"]


@dataclass(slots=True)
class OrderRequest:
    symbol: str
    side: Side
    quantity: int
    order_type: OrderType = "MARKET"
    limit_price: float | None = None
    reference_price: float | None = None
    current_position_quantity: int = 0


@dataclass(slots=True)
class RiskDecision:
    approved: bool
    reason: str
