from __future__ import annotations

from abc import ABC, abstractmethod

from ibkr_trading_agent.models import OrderRequest


class TradingStrategy(ABC):
    """Placeholder strategy contract for future alpha modules."""

    @abstractmethod
    def generate_order(self) -> OrderRequest | None:
        raise NotImplementedError
