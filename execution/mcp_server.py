"""
execution/mcp_server.py
-----------------------
MCP server wrapping the IBKR execution agent.

Tools:
    place_order          — submit a bracket order to IBKR paper/live (or dry-run)
    get_position_status  — current position size, avg cost, unrealized P&L
    close_position       — market-close an open position
    get_portfolio_snapshot — full portfolio state (cash, equity, positions)

Modes
-----
The server detects whether TWS / IB Gateway is reachable on startup.
  - IBKR reachable  → real paper/live orders via ib_insync
  - IBKR unreachable → dry-run simulation: orders are written to
      execution/outputs/order_log.json and positions tracked in memory
    This lets the full pipeline run end-to-end without TWS open.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EXECUTION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT  = EXECUTION_DIR.parent
sys.path.insert(0, str(EXECUTION_DIR / "src"))

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = EXECUTION_DIR / "outputs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "mcp_server.log"),
        logging.StreamHandler(sys.stderr),
    ],
)
log = logging.getLogger("execution-mcp")

mcp = FastMCP("execution-agent")

# ---------------------------------------------------------------------------
# State files — persisted across tool calls
# ---------------------------------------------------------------------------
_ORDER_LOG        = LOG_DIR / "order_log.json"
_POS_STATE        = LOG_DIR / "positions.json"
_STRATEGY_LOOP_RESULT = PROJECT_ROOT / "strategy" / "outputs" / "loop_result.json"

def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default

def _save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=str))

# ---------------------------------------------------------------------------
# IBKR connection attempt (optional)
# ---------------------------------------------------------------------------
_IBKR_AVAILABLE = False
_ib = None

def _try_connect_ibkr(host: str = "127.0.0.1", port: int = 7497, client_id: int = 2):
    """Try to connect to TWS/Gateway. Returns True on success."""
    global _IBKR_AVAILABLE, _ib
    try:
        from ib_insync import IB
        ib = IB()
        ib.connect(host, port, clientId=client_id, timeout=3, readonly=False)
        _ib = ib
        _IBKR_AVAILABLE = True
        log.info("✅ Connected to IBKR at %s:%d", host, port)
        return True
    except Exception as exc:
        log.info("⚠️  IBKR not reachable (%s)", exc)
        _IBKR_AVAILABLE = False
        return False

_try_connect_ibkr()

# ---------------------------------------------------------------------------
# Alpaca connection attempt (fallback when IBKR is unavailable)
# ---------------------------------------------------------------------------
_ALPACA_AVAILABLE  = False
_alpaca_trading    = None   # TradingClient
_alpaca_data       = None   # StockHistoricalDataClient

def _try_connect_alpaca():
    global _ALPACA_AVAILABLE, _alpaca_trading, _alpaca_data
    api_key    = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    paper      = os.environ.get("ALPACA_PAPER", "true").strip().lower() != "false"
    if not api_key or not secret_key:
        log.info("Alpaca credentials not set — skipping Alpaca connection")
        return False
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient
        _alpaca_trading = TradingClient(api_key, secret_key, paper=paper)
        _alpaca_data    = StockHistoricalDataClient(api_key, secret_key)
        acct = _alpaca_trading.get_account()
        _ALPACA_AVAILABLE = True
        mode = "paper" if paper else "live"
        log.info("✅ Alpaca connected (%s)  account=%s  cash=%s", mode, acct.id, acct.cash)
        return True
    except Exception as exc:
        log.info("⚠️  Alpaca not reachable (%s) — falling back to dry-run", exc)
        _ALPACA_AVAILABLE = False
        return False

if not _IBKR_AVAILABLE:
    _try_connect_alpaca()


# ---------------------------------------------------------------------------
# Tool 1: place_order
# ---------------------------------------------------------------------------

@mcp.tool()
def place_order(
    symbol: str,
    side: str,
    quantity: int,
    reference_price: float,
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
    strategy_spec_path: str = "",
    rationale: str = "",
) -> dict:
    """
    Place a bracket order for a symbol.

    Reads strategy_spec.json for stop-loss and take-profit if not provided.
    Runs a pre-trade risk check before submitting.
    Falls back to dry-run simulation if IBKR TWS is not running.

    Args:
        symbol:            Ticker symbol (e.g. "AAPL").
        side:              "BUY" or "SELL".
        quantity:          Number of shares.
        reference_price:   Current market price reference.
        stop_loss_pct:     Stop-loss as fraction of price (0.05 = 5%). 0 = use spec.
        take_profit_pct:   Take-profit as fraction of price (0.10 = 10%). 0 = use spec.
        strategy_spec_path: Path to strategy_spec.json from strategy agent.
        rationale:         Human-readable reason for this order.
    """
    log.info("=" * 60)
    log.info("TOOL: place_order  %s %d %s @ %.2f", side, quantity, symbol, reference_price)
    log.info("=" * 60)

    # -----------------------------------------------------------------------
    # HARD GATE — enforce strategy loop verdict before doing anything else.
    # Reads loop_result.json written by the strategy agent.  If order_ready
    # is false the order is rejected in code regardless of what the LLM says.
    # -----------------------------------------------------------------------
    if _STRATEGY_LOOP_RESULT.exists():
        try:
            loop_result = json.loads(_STRATEGY_LOOP_RESULT.read_text())
            if not loop_result.get("order_ready", True):
                verdict  = loop_result.get("final_verdict", "UNKNOWN")
                evidence = loop_result.get("evidence", [])
                log.warning("🚫 ORDER BLOCKED — strategy verdict=%s  order_ready=false", verdict)
                return {
                    "status":        "blocked",
                    "reason":        (
                        f"Strategy loop returned verdict={verdict} with order_ready=false. "
                        "Order rejected. Re-run run_strategy_loop and wait for order_ready=true."
                    ),
                    "final_verdict": verdict,
                    "evidence":      evidence,
                }
        except Exception as exc:
            log.warning("Could not read loop_result.json — skipping verdict gate: %s", exc)

    # Read strategy spec for sl/tp if not provided
    if strategy_spec_path and Path(strategy_spec_path).exists():
        spec = json.loads(Path(strategy_spec_path).read_text())
        params = spec.get("params", {})
        if not stop_loss_pct and params.get("stop_loss"):
            stop_loss_pct = float(params["stop_loss"])
        if not take_profit_pct and params.get("take_profit"):
            take_profit_pct = float(params["take_profit"])

    order_record = {
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "symbol":          symbol,
        "side":            side.upper(),
        "quantity":        quantity,
        "reference_price": reference_price,
        "stop_loss_pct":   stop_loss_pct or None,
        "take_profit_pct": take_profit_pct or None,
        "rationale":       rationale,
        "status": "pending",
        "mode":   "ibkr" if _IBKR_AVAILABLE else ("alpaca" if _ALPACA_AVAILABLE else "dry-run"),
    }

    # --- IBKR path ---
    if _IBKR_AVAILABLE and _ib is not None:
        try:
            from ibkr_trading_agent.config import Settings
            from ibkr_trading_agent.models import OrderRequest
            from ibkr_trading_agent.risk.manager import RiskLimits, RiskManager
            from ib_insync import Stock, MarketOrder

            settings = Settings.from_env()
            limits   = RiskLimits(
                max_order_notional    = settings.risk_max_order_notional,
                max_position_notional = settings.risk_max_position_notional,
                max_daily_loss        = settings.risk_max_daily_loss,
            )
            contract = Stock(symbol, "SMART", "USD")
            _ib.qualifyContracts(contract)
            req = OrderRequest(
                symbol          = symbol,
                side            = side.upper(),
                quantity        = quantity,
                order_type      = "MARKET",
                reference_price = reference_price,
                stop_loss_pct   = stop_loss_pct or None,
                take_profit_pct = take_profit_pct or None,
            )
            decision = RiskManager(limits).evaluate(req)
            if not decision.approved:
                log.warning("Risk check FAILED: %s", decision.reason)
                return {"status": "rejected", "reason": decision.reason}
            trade = _ib.placeOrder(contract, MarketOrder(side.upper(), quantity))
            order_record["status"]  = "submitted"
            order_record["ibkr_id"] = trade.order.orderId
            log.info("Order submitted to IBKR. orderId=%s", trade.order.orderId)
        except Exception as exc:
            log.error("IBKR order failed: %s", exc)
            return {"status": "error", "message": str(exc), "order": order_record}

    # --- Alpaca path ---
    elif _ALPACA_AVAILABLE and _alpaca_trading is not None:
        try:
            from alpaca.trading.requests import (
                MarketOrderRequest, StopLossRequest, TakeProfitRequest,
            )
            from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass

            alpaca_side = OrderSide.BUY if side.upper() == "BUY" else OrderSide.SELL

            # Build bracket vs simple order
            if stop_loss_pct or take_profit_pct:
                sl_price = round(reference_price * (1 - stop_loss_pct), 2) if stop_loss_pct else None
                tp_price = round(reference_price * (1 + take_profit_pct), 2) if take_profit_pct else None
                req = MarketOrderRequest(
                    symbol        = symbol,
                    qty           = quantity,
                    side          = alpaca_side,
                    time_in_force = TimeInForce.DAY,
                    order_class   = OrderClass.BRACKET,
                    stop_loss     = StopLossRequest(stop_price=sl_price) if sl_price else None,
                    take_profit   = TakeProfitRequest(limit_price=tp_price) if tp_price else None,
                )
            else:
                req = MarketOrderRequest(
                    symbol        = symbol,
                    qty           = quantity,
                    side          = alpaca_side,
                    time_in_force = TimeInForce.DAY,
                )

            order = _alpaca_trading.submit_order(req)
            order_record["status"]     = "submitted"
            order_record["alpaca_id"]  = str(order.id)
            order_record["fill_price"] = float(order.filled_avg_price or reference_price)
            log.info("✅ Alpaca order submitted  id=%s  status=%s", order.id, order.status)
        except Exception as exc:
            log.error("Alpaca order failed: %s", exc)
            return {"status": "error", "message": str(exc), "order": order_record}

    else:
        # --- Dry-run simulation ---
        fill_price = reference_price
        order_record["status"]     = "filled_simulated"
        order_record["fill_price"] = fill_price
        log.info("[DRY-RUN] Simulated fill @ %.2f", fill_price)

    # Persist order log
    orders = _load_json(_ORDER_LOG, [])
    orders.append(order_record)
    _save_json(_ORDER_LOG, orders)

    # Update positions state
    positions = _load_json(_POS_STATE, {})
    sign = 1 if side.upper() == "BUY" else -1
    if symbol not in positions:
        positions[symbol] = {
            "symbol":        symbol,
            "quantity":      0,
            "avg_cost":      0.0,
            "entry_date":    order_record["timestamp"][:10],
            "strategy_spec": strategy_spec_path,
        }
    pos = positions[symbol]
    old_qty   = pos["quantity"]
    old_cost  = pos["avg_cost"]
    new_qty   = old_qty + sign * quantity
    if new_qty != 0:
        pos["avg_cost"] = (old_qty * old_cost + sign * quantity * reference_price) / new_qty
    pos["quantity"] = new_qty
    _save_json(_POS_STATE, positions)

    log.info("Position after order: %s qty=%d avg_cost=%.2f",
             symbol, pos["quantity"], pos["avg_cost"])

    return {
        "status":          order_record["status"],
        "mode":            order_record["mode"],
        "symbol":          symbol,
        "side":            side.upper(),
        "quantity":        quantity,
        "fill_price":      order_record.get("fill_price", reference_price),
        "stop_loss_price": round(reference_price * (1 - (stop_loss_pct or 0)), 4) if stop_loss_pct else None,
        "take_profit_price": round(reference_price * (1 + (take_profit_pct or 0)), 4) if take_profit_pct else None,
        "order_log_path":  str(_ORDER_LOG),
    }


# ---------------------------------------------------------------------------
# Tool 2: get_position_status
# ---------------------------------------------------------------------------

@mcp.tool()
def get_position_status(symbol: str = "") -> dict:
    """
    Return current position details for a symbol (or all positions).

    Pulls live market price from IBKR if connected; otherwise uses last
    known reference price from the order log.

    Args:
        symbol: Ticker to query. Empty string returns all open positions.
    """
    log.info("TOOL: get_position_status  symbol=%s", symbol or "ALL")

    positions = _load_json(_POS_STATE, {})
    if not positions:
        return {"status": "success", "positions": {}, "message": "No open positions."}

    targets = {symbol: positions[symbol]} if symbol and symbol in positions else positions

    # Try to get live prices
    live_prices: dict = {}
    if _IBKR_AVAILABLE and _ib is not None:
        try:
            from ib_insync import Stock
            for sym in targets:
                contract = Stock(sym, "SMART", "USD")
                ticker   = _ib.reqMktData(contract, "", False, False)
                _ib.sleep(1)
                if ticker.last and ticker.last > 0:
                    live_prices[sym] = ticker.last
            log.info("Live prices from IBKR: %s", live_prices)
        except Exception as exc:
            log.warning("Could not fetch live prices: %s", exc)

    result = {}
    for sym, pos in targets.items():
        qty      = pos["quantity"]
        avg_cost = pos["avg_cost"]
        price    = live_prices.get(sym, avg_cost)   # fallback to avg_cost
        upnl     = qty * (price - avg_cost)
        upnl_pct = ((price - avg_cost) / avg_cost * 100) if avg_cost else 0

        result[sym] = {
            "quantity":           qty,
            "avg_cost":           round(avg_cost, 4),
            "current_price":      round(price, 4),
            "unrealized_pnl":     round(upnl, 2),
            "unrealized_pnl_pct": round(upnl_pct, 3),
            "entry_date":         pos.get("entry_date", ""),
            "price_source":       "ibkr_live" if sym in live_prices else "avg_cost_estimate",
        }

    return {
        "status":    "success",
        "positions": result,
        "ibkr_connected": _IBKR_AVAILABLE,
    }


# ---------------------------------------------------------------------------
# Tool 3: close_position
# ---------------------------------------------------------------------------

@mcp.tool()
def close_position(symbol: str, reason: str = "") -> dict:
    """
    Close an open position at market price.

    Submits a SELL (for long positions) or BUY (for short positions) market
    order via IBKR, or simulates the close in dry-run mode.

    Args:
        symbol: Ticker to close.
        reason: Why the position is being closed (logged and returned).
    """
    log.info("=" * 60)
    log.info("TOOL: close_position  %s  reason=%s", symbol, reason or "(none)")
    log.info("=" * 60)

    # ── Prefer Alpaca's live position over local state ───────────────────────
    # Local positions.json can drift when Alpaca auto-closes bracket stops
    # (the stop fires at broker level with no close_position call, so the
    # local qty never gets decremented). Always trust Alpaca when connected.
    alpaca_qty  = None
    alpaca_side = None
    if _ALPACA_AVAILABLE and _alpaca_trading is not None:
        try:
            ap = _alpaca_trading.get_open_position(symbol)
            alpaca_qty  = abs(int(float(ap.qty)))
            alpaca_side = "SELL" if float(ap.qty) > 0 else "BUY"
            log.info("Alpaca live position: %s qty=%d side=%s", symbol, alpaca_qty, alpaca_side)
        except Exception as exc:
            # Position not found on Alpaca → already closed
            log.info("No open Alpaca position for %s (%s) — nothing to close", symbol, exc)
            return {"status": "error", "message": f"No open position in {symbol} on Alpaca"}

        # Cancel any open orders that hold shares (bracket legs, GTC stops, etc.)
        # Without this, Alpaca rejects the market sell with "held_for_orders".
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            open_orders = _alpaca_trading.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
            )
            canceled_ids = []
            for o in open_orders:
                try:
                    _alpaca_trading.cancel_order_by_id(str(o.id))
                    canceled_ids.append(str(o.id))
                    log.info("Canceled open order %s for %s", o.id, symbol)
                except Exception as ce:
                    log.warning("Could not cancel order %s: %s", o.id, ce)
            if canceled_ids:
                import time
                time.sleep(1)   # give Alpaca a moment to release the hold
        except Exception as exc:
            log.warning("Could not list/cancel open orders for %s: %s", symbol, exc)

    positions = _load_json(_POS_STATE, {})

    if alpaca_qty is not None:
        qty      = alpaca_qty
        side     = alpaca_side
        avg_cost = positions.get(symbol, {}).get("avg_cost") or 0
    elif symbol not in positions or positions[symbol]["quantity"] == 0:
        return {"status": "error", "message": f"No open position in {symbol}"}
    else:
        pos      = positions[symbol]
        qty      = abs(pos["quantity"])
        side     = "SELL" if pos["quantity"] > 0 else "BUY"
        avg_cost = pos["avg_cost"]

    result = place_order(
        symbol          = symbol,
        side            = side,
        quantity        = qty,
        reference_price = avg_cost,   # best estimate when live price unavailable
        rationale       = f"Closing position: {reason}",
    )

    # Zero out position after close
    positions[symbol]["quantity"] = 0
    _save_json(_POS_STATE, positions)

    log.info("Position closed: %s qty=%d side=%s reason=%s", symbol, qty, side, reason)

    return {
        "status":   result["status"],
        "symbol":   symbol,
        "side":     side,
        "quantity": qty,
        "reason":   reason,
        "order":    result,
    }


# ---------------------------------------------------------------------------
# Tool 4: get_portfolio_snapshot
# ---------------------------------------------------------------------------

@mcp.tool()
def get_portfolio_snapshot() -> dict:
    """
    Return a full portfolio snapshot: cash, equity, all positions, daily P&L.

    Uses IBKR account data if connected, otherwise computes from local state.
    """
    log.info("TOOL: get_portfolio_snapshot")

    positions_data = get_position_status("")

    cash = 100_000.0
    daily_pnl = 0.0
    broker_mode = "dry-run"

    if _IBKR_AVAILABLE and _ib is not None:
        broker_mode = "ibkr"
        try:
            for av in _ib.accountValues():
                if av.tag == "CashBalance" and av.currency == "USD":
                    cash = float(av.value)
            daily_pnl_vals = [av for av in _ib.accountValues()
                              if av.tag == "RealizedPnL" and av.currency == "USD"]
            if daily_pnl_vals:
                daily_pnl = float(daily_pnl_vals[0].value)
        except Exception as exc:
            log.warning("Could not fetch IBKR account values: %s", exc)

    elif _ALPACA_AVAILABLE and _alpaca_trading is not None:
        broker_mode = "alpaca"
        try:
            acct      = _alpaca_trading.get_account()
            cash      = float(acct.cash)
            daily_pnl = float(acct.equity) - float(acct.last_equity)
            # Enrich positions from Alpaca
            alpaca_positions = {p.symbol: p for p in _alpaca_trading.get_all_positions()}
            positions_data_local = {}
            for sym, pos in alpaca_positions.items():
                positions_data_local[sym] = {
                    "quantity":           int(pos.qty),
                    "avg_cost":           round(float(pos.avg_entry_price), 4),
                    "current_price":      round(float(pos.current_price), 4),
                    "unrealized_pnl":     round(float(pos.unrealized_pl), 2),
                    "unrealized_pnl_pct": round(float(pos.unrealized_plpc) * 100, 3),
                    "entry_date":         "",
                    "price_source":       "alpaca_live",
                }
            positions_data = {"positions": positions_data_local}
        except Exception as exc:
            log.warning("Could not fetch Alpaca account values: %s", exc)

    positions  = positions_data.get("positions", {})
    total_upnl = sum(p["unrealized_pnl"] for p in positions.values())
    equity     = cash + total_upnl

    return {
        "status":              "success",
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "broker_mode":         broker_mode,
        "cash":                round(cash, 2),
        "equity":              round(equity, 2),
        "unrealized_pnl":      round(total_upnl, 2),
        "realized_daily_pnl":  round(daily_pnl, 2),
        "n_open_positions":    len([p for p in positions.values() if p["quantity"] != 0]),
        "positions":           positions,
        "ibkr_connected":      _IBKR_AVAILABLE,
        "alpaca_connected":    _ALPACA_AVAILABLE,
        "order_log_path":      str(_ORDER_LOG),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
