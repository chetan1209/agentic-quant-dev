from __future__ import annotations

from ib_insync import IB, Stock


class IBKRClient:
    def __init__(self, host: str, port: int, client_id: int) -> None:
        self._host = host
        self._port = port
        self._client_id = client_id
        self._ib = IB()

    @property
    def ib(self) -> IB:
        return self._ib

    def connect(self) -> None:
        if not self._ib.isConnected():
            self._ib.connect(self._host, self._port, clientId=self._client_id)

    def disconnect(self) -> None:
        if self._ib.isConnected():
            self._ib.disconnect()

    def stock_contract(self, symbol: str, exchange: str = "SMART", currency: str = "USD") -> Stock:
        return Stock(symbol, exchange, currency)
