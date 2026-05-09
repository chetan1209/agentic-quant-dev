from __future__ import annotations

import argparse
import logging
import sys

from ibkr_trading_agent.app import TradingApplication
from ibkr_trading_agent.config import Settings
from ibkr_trading_agent.models import OrderRequest

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("ibkr_trading_agent")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit an order to IBKR with risk + portfolio checks."
    )
    parser.add_argument("side", choices=["buy", "sell"])
    parser.add_argument("symbol")
    parser.add_argument(
        "quantity",
        type=int,
        nargs="?",
        default=None,
        help="Explicit share quantity. If omitted, the configured PositionSizer decides.",
    )
    parser.add_argument("--order-type", choices=["market", "limit"], default="market")
    parser.add_argument("--limit-price", type=float)
    parser.add_argument(
        "--reference-price",
        type=float,
        help="Price used for pre-trade risk checks; required for market orders.",
    )
    parser.add_argument(
        "--vol-estimate",
        type=float,
        default=None,
        help="Optional per-symbol volatility estimate consumed by equal_risk sizing.",
    )
    parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=None,
        help="Attach a stop-loss as a fraction of reference_price (e.g. 0.05 = 5%).",
    )
    parser.add_argument(
        "--take-profit-pct",
        type=float,
        default=None,
        help="Attach a take-profit as a fraction of reference_price (e.g. 0.10 = 10%).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run risk + sizing but do not contact IBKR or apply the fill.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.from_env()
    app = TradingApplication(settings)

    side = args.side.upper()
    symbol = args.symbol.upper()
    reference_price = args.reference_price or args.limit_price
    if reference_price is None:
        log.error("A --reference-price (or --limit-price) is required.")
        sys.exit(2)

    quantity = args.quantity
    if quantity is None:
        quantity = app.sizer.size(
            symbol=symbol,
            side=side,
            reference_price=reference_price,
            vol_estimate=args.vol_estimate,
        )
        log.info("Sizer (%s) decided quantity=%d for %s", settings.sizing.mode, quantity, symbol)

    order = OrderRequest(
        symbol=symbol,
        side=side,
        quantity=quantity,
        order_type=args.order_type.upper(),
        limit_price=args.limit_price,
        reference_price=reference_price,
        current_position_quantity=app.portfolio.get_position_quantity(symbol),
        stop_loss_pct=args.stop_loss_pct,
        take_profit_pct=args.take_profit_pct,
    )

    if args.dry_run:
        from ibkr_trading_agent.risk.manager import RiskManager  # noqa: F401
        decision = app._risk.evaluate(order)  # type: ignore[attr-defined]
        log.info("[dry-run] decision=%s reason=%s", decision.approved, decision.reason)
        return

    app.connect()
    try:
        trade = app.submit_order(order)
        log.info("Submitted %s. IBKR status: %s", symbol, trade.orderStatus.status)
    finally:
        app.disconnect()


if __name__ == "__main__":
    main()
