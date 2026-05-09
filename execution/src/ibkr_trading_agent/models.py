from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal


Side = Literal["BUY", "SELL"]
OrderType = Literal["MARKET", "LIMIT"]
SizingMode = Literal["fixed_quantity", "fixed_notional", "equal_risk"]


@dataclass(slots=True)
class OrderRequest:
    symbol: str
    side: Side
    quantity: int
    order_type: OrderType = "MARKET"
    limit_price: float | None = None
    reference_price: float | None = None
    current_position_quantity: int = 0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None

    @property
    def is_bracket(self) -> bool:
        return self.stop_loss_pct is not None or self.take_profit_pct is not None

    def stop_loss_price(self) -> float | None:
        if self.stop_loss_pct is None or self.reference_price is None:
            return None
        if self.side == "BUY":
            return round(self.reference_price * (1 - self.stop_loss_pct), 4)
        return round(self.reference_price * (1 + self.stop_loss_pct), 4)

    def take_profit_price(self) -> float | None:
        if self.take_profit_pct is None or self.reference_price is None:
            return None
        if self.side == "BUY":
            return round(self.reference_price * (1 + self.take_profit_pct), 4)
        return round(self.reference_price * (1 - self.take_profit_pct), 4)


@dataclass(slots=True)
class RiskDecision:
    approved: bool
    reason: str


@dataclass(slots=True)
class Position:
    symbol: str
    quantity: int = 0
    avg_cost: float = 0.0
    market_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.market_price

    @property
    def unrealized_pnl(self) -> float:
        return self.quantity * (self.market_price - self.avg_cost)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "quantity": self.quantity,
            "avg_cost": self.avg_cost,
            "market_price": self.market_price,
            "market_value": self.market_value,
            "unrealized_pnl": self.unrealized_pnl,
        }


@dataclass(slots=True)
class PortfolioSnapshot:
    timestamp: str
    cash: float
    positions: Dict[str, Position] = field(default_factory=dict)
    realized_daily_pnl: float = 0.0

    @property
    def gross_exposure(self) -> float:
        return sum(abs(p.market_value) for p in self.positions.values())

    @property
    def net_exposure(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def equity(self) -> float:
        return self.cash + self.net_exposure

    @property
    def gross_leverage(self) -> float:
        return self.gross_exposure / self.equity if self.equity > 0 else float("inf")

    def concentration_pct(self, symbol: str) -> float:
        if self.equity <= 0:
            return float("inf")
        pos = self.positions.get(symbol)
        if pos is None:
            return 0.0
        return abs(pos.market_value) / self.equity

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "cash": self.cash,
            "equity": self.equity,
            "gross_exposure": self.gross_exposure,
            "net_exposure": self.net_exposure,
            "gross_leverage": self.gross_leverage,
            "realized_daily_pnl": self.realized_daily_pnl,
            "positions": {s: p.to_dict() for s, p in self.positions.items()},
        }


@dataclass(slots=True)
class SizingConfig:
    mode: SizingMode = "fixed_quantity"
    fixed_quantity: int = 10
    fixed_notional: float = 5_000.0
    risk_per_trade_pct: float = 0.005
    default_vol_pct: float = 0.02
    min_quantity: int = 1
