from __future__ import annotations

import argparse

from ibkr_trading_agent.app import TradingApplication
from ibkr_trading_agent.config import Settings
from ibkr_trading_agent.models import OrderRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit an order to IBKR with basic risk checks.")
    parser.add_argument("side", choices=["buy", "sell"])
    parser.add_argument("symbol")
    parser.add_argument("quantity", type=int)
    parser.add_argument("--order-type", choices=["market", "limit"], default="market")
    parser.add_argument("--limit-price", type=float)
    parser.add_argument(
        "--reference-price",
        type=float,
        help="Price used for pre-trade risk checks, required for market orders.",
    )
    parser.add_argument(
        "--current-position-quantity",
        type=int,
        default=0,
        help="Current signed position for exposure checks.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.from_env()
    app = TradingApplication(settings)

    order = OrderRequest(
        symbol=args.symbol.upper(),
        side=args.side.upper(),
        quantity=args.quantity,
        order_type=args.order_type.upper(),
        limit_price=args.limit_price,
        reference_price=args.reference_price or args.limit_price,
        current_position_quantity=args.current_position_quantity,
    )

    app.connect()
    try:
        trade = app.submit_order(order)
        print(f"Submitted order for {order.symbol}. IBKR status: {trade.orderStatus.status}")
    finally:
        app.disconnect()


if __name__ == "__main__":
    main()
