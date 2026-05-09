from __future__ import annotations

import logging
from typing import Optional

from ibkr_trading_agent.models import SizingConfig
from ibkr_trading_agent.portfolio.portfolio_service import PortfolioService

logger = logging.getLogger(__name__)


class PositionSizer:
    """Decides quantity for an order, given a sizing policy and portfolio state.

    Supported modes:
      - ``fixed_quantity``: always emit ``config.fixed_quantity`` shares.
      - ``fixed_notional``: ``floor(config.fixed_notional / reference_price)``.
      - ``equal_risk``: vol-targeted. ``risk_dollars = equity * risk_per_trade_pct``,
        ``stop_distance = vol_estimate * reference_price``,
        ``quantity = floor(risk_dollars / stop_distance)``.
        Falls back to ``config.default_vol_pct`` when no per-symbol vol is given.
    """

    def __init__(self, config: SizingConfig, portfolio: Optional[PortfolioService] = None) -> None:
        self._config = config
        self._portfolio = portfolio

    def size(
        self,
        symbol: str,
        side: str,
        reference_price: float,
        vol_estimate: Optional[float] = None,
    ) -> int:
        if reference_price <= 0:
            raise ValueError(f"reference_price must be positive (got {reference_price}).")

        cfg = self._config
        if cfg.mode == "fixed_quantity":
            qty = cfg.fixed_quantity
        elif cfg.mode == "fixed_notional":
            qty = int(cfg.fixed_notional // reference_price)
        elif cfg.mode == "equal_risk":
            equity = self._portfolio.snapshot().equity if self._portfolio else 100_000.0
            if equity <= 0:
                logger.warning("equal_risk sizing: equity <= 0, falling back to min_quantity.")
                return cfg.min_quantity
            risk_dollars = equity * cfg.risk_per_trade_pct
            vol = vol_estimate if (vol_estimate and vol_estimate > 0) else cfg.default_vol_pct
            stop_distance = vol * reference_price
            if stop_distance <= 0:
                return cfg.min_quantity
            qty = int(risk_dollars // stop_distance)
        else:
            raise ValueError(f"Unknown sizing mode: {cfg.mode}")

        return max(qty, cfg.min_quantity)
