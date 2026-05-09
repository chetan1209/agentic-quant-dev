from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

from ibkr_trading_agent.models import Position, PortfolioSnapshot

if TYPE_CHECKING:
    from ibkr_trading_agent.broker.ibkr_client import IBKRClient

logger = logging.getLogger(__name__)


class PortfolioService:
    """Tracks cash, positions, and realized daily P&L.

    Two modes:
      - **Offline**: no broker, in-memory state only. Useful for tests, dry-run,
        and demo mode where TWS isn't available.
      - **Live**: wraps an IBKRClient and refreshes positions + cash from the
        broker. Local fills still update the in-memory state so risk checks
        see them before IBKR's snapshot catches up.
    """

    def __init__(
        self,
        broker: Optional["IBKRClient"] = None,
        starting_cash: float = 100_000.0,
    ) -> None:
        self._broker = broker
        self._cash = starting_cash
        self._positions: Dict[str, Position] = {}
        self._realized_pnl_today = 0.0
        self._daily_anchor_date = self._today_iso()

    @staticmethod
    def _today_iso() -> str:
        return datetime.now(timezone.utc).date().isoformat()

    def _maybe_roll_day(self) -> None:
        today = self._today_iso()
        if today != self._daily_anchor_date:
            logger.info("Rolling daily P&L: %s → %s", self._daily_anchor_date, today)
            self._daily_anchor_date = today
            self._realized_pnl_today = 0.0

    def refresh_from_broker(self) -> None:
        """Pull live positions + cash from IBKR. No-op if broker is offline."""
        if self._broker is None or not self._broker.ib.isConnected():
            logger.debug("PortfolioService.refresh_from_broker: broker offline; skipping.")
            return

        try:
            account_values = self._broker.ib.accountValues()
        except Exception as exc:
            logger.warning("Could not fetch IBKR account values: %s", exc)
            account_values = []

        for av in account_values:
            if getattr(av, "tag", "") == "TotalCashValue" and getattr(av, "currency", "") == "USD":
                try:
                    self._cash = float(av.value)
                except (TypeError, ValueError):
                    pass
                break

        try:
            ibkr_positions = self._broker.ib.positions()
        except Exception as exc:
            logger.warning("Could not fetch IBKR positions: %s", exc)
            return

        live: Dict[str, Position] = {}
        for p in ibkr_positions:
            symbol = getattr(p.contract, "symbol", None)
            if not symbol:
                continue
            qty = int(p.position)
            avg_cost = float(getattr(p, "avgCost", 0.0))
            existing = self._positions.get(symbol)
            market_price = existing.market_price if existing else avg_cost
            live[symbol] = Position(
                symbol=symbol,
                quantity=qty,
                avg_cost=avg_cost,
                market_price=market_price,
            )
        self._positions = live

    def apply_fill(self, symbol: str, side: str, quantity: int, price: float) -> float:
        """Update local state after a fill. Returns realized P&L from this fill (0 for opens).

        Handles four cases:
          1. Open / add to existing same-direction position → update weighted avg cost.
          2. Close part of opposite-direction position → realize P&L on closed quantity.
          3. Flip from long to short (or vice versa) → realize P&L on full close, open
             remainder at fill price.
          4. New position → straight set.
        """
        self._maybe_roll_day()
        if quantity <= 0:
            raise ValueError("Fill quantity must be positive.")
        signed = quantity if side.upper() == "BUY" else -quantity
        notional = signed * price
        self._cash -= notional

        pos = self._positions.get(symbol)
        if pos is None or pos.quantity == 0:
            self._positions[symbol] = Position(
                symbol=symbol,
                quantity=signed,
                avg_cost=price,
                market_price=price,
            )
            return 0.0

        same_direction = (pos.quantity > 0 and signed > 0) or (pos.quantity < 0 and signed < 0)
        if same_direction:
            new_qty = pos.quantity + signed
            pos.avg_cost = (pos.avg_cost * pos.quantity + price * signed) / new_qty
            pos.quantity = new_qty
            pos.market_price = price
            return 0.0

        closing_qty = min(abs(signed), abs(pos.quantity))
        realized = closing_qty * (price - pos.avg_cost) * (1 if pos.quantity > 0 else -1)
        self._realized_pnl_today += realized

        new_qty = pos.quantity + signed
        if new_qty == 0:
            self._positions.pop(symbol, None)
        elif (new_qty > 0) == (pos.quantity > 0):
            pos.quantity = new_qty
            pos.market_price = price
        else:
            self._positions[symbol] = Position(
                symbol=symbol,
                quantity=new_qty,
                avg_cost=price,
                market_price=price,
            )
        return realized

    def update_market_price(self, symbol: str, price: float) -> None:
        pos = self._positions.get(symbol)
        if pos is not None and price > 0:
            pos.market_price = price

    def get_position_quantity(self, symbol: str) -> int:
        pos = self._positions.get(symbol)
        return pos.quantity if pos else 0

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def realized_daily_pnl(self) -> float:
        self._maybe_roll_day()
        return self._realized_pnl_today

    def snapshot(self) -> PortfolioSnapshot:
        positions_copy = {
            s: Position(
                symbol=p.symbol,
                quantity=p.quantity,
                avg_cost=p.avg_cost,
                market_price=p.market_price,
            )
            for s, p in self._positions.items()
        }
        return PortfolioSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            cash=self._cash,
            positions=positions_copy,
            realized_daily_pnl=self.realized_daily_pnl,
        )

    def save_snapshot(self, path: Path) -> None:
        path.write_text(json.dumps(self.snapshot().to_dict(), indent=2))
        logger.info("Portfolio snapshot written to %s", path)
