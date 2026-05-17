"""
monitor/mcp_server.py
---------------------
MCP server for live position monitoring in paper/live trading.

Tools:
    start_monitor        — register a position to watch (after order is placed)
    get_position_health  — poll IBKR for current price, compute health snapshot
    stop_monitor         — deregister a position (after close)
    get_all_monitors     — return health of all active monitored positions
    run_autonomous_cycle — single iteration of the full autonomous loop: health →
                           EXIT_NOW / RE_RESEARCH / INGEST_MORE / WARN / HOLD

How it works
------------
After the execution agent places an order, the orchestrator calls start_monitor
with the symbol and strategy spec. Every time get_position_health is called
(expected every 15 min during market hours), it:

  1. Gets the current price from IBKR market data (or simulates if unavailable)
  2. Recomputes the signal value (momentum_5d) from recent price history
  3. Returns a structured health snapshot the LLM reasons over to decide:
       - HOLD        (everything fine)
       - WARN        (signal weakening, approaching stop)
       - EXIT_NOW    (stop hit, or strong signal reversal)
       - RE_RESEARCH (market regime changed completely)
       - INGEST_MORE (need fresher data to recompute signal)

The LLM (not hardcoded rules) makes the final routing decision.

State is persisted in monitor/outputs/monitor_state.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path

MONITOR_DIR  = Path(__file__).resolve().parent
PROJECT_ROOT = MONITOR_DIR.parent
EXEC_SRC_DIR = PROJECT_ROOT / "execution" / "src"
sys.path.insert(0, str(EXEC_SRC_DIR))

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = MONITOR_DIR / "outputs"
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
log = logging.getLogger("monitor-mcp")

mcp = FastMCP("monitor-agent")

# ---------------------------------------------------------------------------
# NCSA LLM config (same as strategy agent)
# ---------------------------------------------------------------------------
_NCSA_URL     = "https://chat.illinois.edu/api/chat-api/chat"
_NCSA_API_KEY = (
    os.environ.get("NCSA_API_KEY", "").strip()
    or os.environ.get("NCSA_CHAT_API_KEY", "").strip()
)
_NCSA_MODEL   = os.environ.get("NCSA_MODEL", "").strip() or "Qwen/Qwen2.5-VL-72B-Instruct"
_NCSA_COURSE  = os.environ.get("NCSA_COURSE_NAME", "IE-421_chetan").strip()
_HAS_NCSA     = bool(_NCSA_API_KEY)

if not _HAS_NCSA:
    log.warning("NCSA_API_KEY not set — data spec derivation will use fallback defaults")

# ---------------------------------------------------------------------------
# Alpaca connection (price + bar data source when IBKR unavailable)
# ---------------------------------------------------------------------------
_ALPACA_AVAILABLE = False
_alpaca_trading   = None
_alpaca_data      = None

def _try_connect_alpaca_monitor():
    global _ALPACA_AVAILABLE, _alpaca_trading, _alpaca_data
    api_key    = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    paper      = os.environ.get("ALPACA_PAPER", "true").strip().lower() != "false"
    if not api_key or not secret_key:
        return False
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient
        _alpaca_trading = TradingClient(api_key, secret_key, paper=paper)
        _alpaca_data    = StockHistoricalDataClient(api_key, secret_key)
        _ALPACA_AVAILABLE = True
        log.info("✅ Monitor: Alpaca connected (%s)", "paper" if paper else "live")
        return True
    except Exception as exc:
        log.info("⚠️  Monitor: Alpaca not reachable (%s)", exc)
        return False

_try_connect_alpaca_monitor()


def _call_ncsa(system_prompt: str, user_message: str) -> str:
    """Call the NCSA chat API (non-streaming) and return the assistant text."""
    payload = {
        "model":          _NCSA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "api_key":        _NCSA_API_KEY,
        "course_name":    _NCSA_COURSE,
        "stream":         False,
        "temperature":    0.1,
        "retrieval_only": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        _NCSA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()

    if not raw:
        raise ValueError("NCSA returned empty response body")

    obj = json.loads(raw)
    if isinstance(obj, dict) and obj.get("error"):
        raise ValueError(f"NCSA error: {obj['error']}")

    text = None
    if isinstance(obj, dict):
        text = obj.get("message")
        if not text:
            choices = obj.get("choices", [])
            if choices:
                text = (choices[0].get("message") or {}).get("content")
        if not text:
            for key in ("response", "text", "content", "answer", "output"):
                text = obj.get(key)
                if text:
                    break
    if not text:
        raise ValueError(f"Could not extract text from NCSA response: {raw[:200]}")
    return text.strip()


_DATA_SPEC_SYSTEM_PROMPT = """\
You are a quantitative trading system architect. Given a Python signal formula,
determine exactly what IBKR historical data is needed to recompute it live.
Return ONLY a valid JSON object with no explanation or markdown.

Required fields:
{
  "bar_type":      "TRADES" | "MIDPOINT" | "BID_ASK",
  "bar_size":      "1 day" | "1 hour" | "5 mins" | "1 min",
  "lookback_bars": <int>,
  "ibkr_duration": "<N> D" | "<N> W" | "<N> M",
  "required_cols": ["close", ...],
  "warmup_note":   "<brief explanation>"
}

Rules:
- lookback_bars must include enough warmup for rolling/EMA ops to stabilise
  (RSI-14 → 40 bars, EMA-26 → 60 bars, regime-filtered → add 200 extra bars)
- ibkr_duration must cover lookback_bars at the chosen bar_size
- required_cols lists every DataFrame column the formula reads
  (close, volume, high, low, trade_count, etc.)
- If formula contains "_regime_filtered" or "regime", set lookback_bars >= 250
"""


def _derive_data_spec(formula: str, signal_column: str) -> dict:
    """
    Ask the NCSA LLM to read the signal formula and return the IBKR
    historical data request spec needed to recompute it live.

    Called once when start_monitor is invoked.  Result is stored in
    monitor_state.json and reused on every get_position_health poll.
    """
    _DEFAULT_SPEC = {
        "bar_type":      "TRADES",
        "bar_size":      "1 day",
        "lookback_bars": 60,
        "ibkr_duration": "90 D",
        "required_cols": ["close"],
        "warmup_note":   "Default fallback — NCSA unavailable or formula parse failed",
    }

    if not _HAS_NCSA or not formula:
        log.info("_derive_data_spec: using fallback defaults (no NCSA key or formula)")
        return _DEFAULT_SPEC

    user_message = (
        f"Signal column: {signal_column}\n\n"
        f"Formula:\n{formula}\n\n"
        "What IBKR historical data request do I need to recompute this signal live?\n"
        "Return only the JSON spec."
    )

    try:
        raw = _call_ncsa(_DATA_SPEC_SYSTEM_PROMPT, user_message)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in LLM response")
        spec = json.loads(match.group())
        # Validate required keys are present
        for key in ("bar_type", "bar_size", "lookback_bars", "ibkr_duration", "required_cols"):
            if key not in spec:
                raise ValueError(f"Missing key in spec: {key}")
        log.info("Data spec derived for %s: %s", signal_column, spec)
        return spec
    except Exception as exc:
        log.warning("_derive_data_spec LLM call failed (%s) — using defaults", exc)
        return _DEFAULT_SPEC


def _fetch_ibkr_bars(symbol: str, data_spec: dict, parquet_path: str = ""):
    """
    Fetch historical OHLCV bars using the LLM-derived data spec.

    Primary:  IBKR reqHistoricalData with spec parameters.
    Fallback: read from parquet (same as before).

    Returns a pandas DataFrame or None.
    """
    import pandas as pd

    # --- IBKR path ---
    if _IBKR_AVAILABLE and _ib is not None:
        try:
            from ib_insync import Stock, util
            contract = Stock(symbol, "SMART", "USD")
            _ib.qualifyContracts(contract)
            bars = _ib.reqHistoricalData(
                contract,
                endDateTime     = "",
                durationStr     = data_spec.get("ibkr_duration", "90 D"),
                barSizeSetting  = data_spec.get("bar_size", "1 day"),
                whatToShow      = data_spec.get("bar_type", "TRADES"),
                useRTH          = True,
                formatDate      = 1,
                keepUpToDate    = False,
            )
            if bars:
                df = util.df(bars)
                log.info("IBKR returned %d bars for %s", len(df), symbol)
                return df
            log.warning("IBKR returned 0 bars for %s", symbol)
        except Exception as exc:
            log.warning("IBKR bar fetch failed for %s: %s — falling back to parquet", symbol, exc)

    # --- Alpaca fallback ---
    if _ALPACA_AVAILABLE and _alpaca_data is not None:
        try:
            import pandas as pd
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
            from datetime import timedelta

            bar_size  = data_spec.get("bar_size", "1 day").lower()
            lookback  = data_spec.get("lookback_bars", 60)

            # Map bar_size string → Alpaca TimeFrame + calendar-day window needed
            if "min" in bar_size:
                # e.g. "1 min", "5 mins" — extract the N
                import re
                n_min = int(re.search(r"\d+", bar_size).group()) if re.search(r"\d+", bar_size) else 1
                timeframe    = TimeFrame(n_min, TimeFrameUnit.Minute)
                # 1-min bars: ~390/day, add 50% buffer + weekends
                cal_days     = max(10, int(lookback / 390 * 1.5 * 7 / 5) + 5)
            elif "hour" in bar_size:
                n_hr = int(re.search(r"\d+", bar_size).group()) if re.search(r"\d+", bar_size) else 1
                timeframe    = TimeFrame(n_hr, TimeFrameUnit.Hour)
                cal_days     = max(10, int(lookback / 6.5 * 1.5 * 7 / 5) + 5)
            else:
                # daily
                timeframe    = TimeFrame.Day
                cal_days     = max(10, int(lookback * 7 / 5) + 10)

            start_date = (datetime.now(timezone.utc) - timedelta(days=cal_days)).date().isoformat()

            req  = StockBarsRequest(symbol_or_symbols=symbol, timeframe=timeframe, start=start_date)
            bars = _alpaca_data.get_stock_bars(req)
            df   = bars.df.reset_index()
            if "symbol" in df.columns:
                df = df[df["symbol"] == symbol].copy()
            df = df.rename(columns={"close": "close", "open": "open",
                                     "high": "high", "low": "low", "volume": "volume"})
            # Rename Alpaca timestamp column → "date" so signal formulas work
            if "timestamp" in df.columns:
                df = df.rename(columns={"timestamp": "date"})
            log.info("Alpaca returned %d %s bars for %s (cal_days=%d)",
                     len(df), bar_size, symbol, cal_days)
            return df
        except Exception as exc:
            log.warning("Alpaca bar fetch failed for %s: %s", symbol, exc)

    # --- Parquet fallback ---
    if parquet_path and Path(parquet_path).exists():
        import pandas as pd
        df = pd.read_parquet(parquet_path)
        if "symbol" in df.columns:
            df = df[df["symbol"] == symbol].copy()
        log.info("Parquet fallback: %d rows for %s", len(df), symbol)
        return df

    return None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
_STATE_FILE      = LOG_DIR / "monitor_state.json"
_CYCLE_LOG_FILE  = LOG_DIR / "autonomous_cycle_log.json"


def _append_cycle_log(entry: dict) -> None:
    """Append one cycle result to autonomous_cycle_log.json."""
    try:
        log_entries = []
        if _CYCLE_LOG_FILE.exists():
            try:
                log_entries = json.loads(_CYCLE_LOG_FILE.read_text())
            except Exception:
                log_entries = []
        log_entries.append(entry)
        _CYCLE_LOG_FILE.write_text(json.dumps(log_entries, indent=2, default=str))
    except Exception as exc:
        log.warning("Could not write cycle log: %s", exc)

def _load_state() -> dict:
    if _STATE_FILE.exists():
        try:
            return json.loads(_STATE_FILE.read_text())
        except Exception:
            pass
    return {}

def _save_state(state: dict) -> None:
    _STATE_FILE.write_text(json.dumps(state, indent=2, default=str))

# ---------------------------------------------------------------------------
# IBKR connection (shared with execution agent if possible)
# ---------------------------------------------------------------------------
_ib = None
_IBKR_AVAILABLE = False

def _try_ibkr(host: str = "127.0.0.1", port: int = 7497, client_id: int = 3):
    global _ib, _IBKR_AVAILABLE
    try:
        from ib_insync import IB
        ib = IB()
        ib.connect(host, port, clientId=client_id, timeout=3)
        _ib = ib
        _IBKR_AVAILABLE = True
        log.info("✅ Monitor connected to IBKR at %s:%d", host, port)
    except Exception as exc:
        log.info("⚠️  IBKR unavailable for monitor (%s) — will simulate prices", exc)

_try_ibkr()


def _get_live_price(symbol: str) -> float | None:
    """Fetch current market price — IBKR first, then Alpaca, then None."""
    # IBKR path
    if _IBKR_AVAILABLE and _ib is not None:
        try:
            from ib_insync import Stock
            contract = Stock(symbol, "SMART", "USD")
            ticker   = _ib.reqMktData(contract, "", False, False)
            _ib.sleep(1.5)
            price = ticker.last or ticker.close or ticker.bid
            _ib.cancelMktData(contract)
            if price and price > 0:
                log.info("IBKR live price %s = %.4f", symbol, price)
                return float(price)
        except Exception as exc:
            log.warning("IBKR price failed for %s: %s", symbol, exc)

    # Alpaca path — try latest quote first, fall back to latest 1-min bar close
    if _ALPACA_AVAILABLE and _alpaca_data is not None:
        # 1. Latest quote (works during market hours)
        try:
            from alpaca.data.requests import StockLatestQuoteRequest
            req   = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            quote = _alpaca_data.get_stock_latest_quote(req)
            price = float(quote[symbol].ask_price or quote[symbol].bid_price or 0)
            if price > 0:
                log.info("Alpaca live quote %s = %.4f", symbol, price)
                return price
        except Exception as exc:
            log.warning("Alpaca quote failed for %s: %s", symbol, exc)

        # 2. Latest 1-min bar close (works after hours / when quote unavailable)
        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            from datetime import timedelta
            start = (datetime.now(timezone.utc) - timedelta(days=3)).date().isoformat()
            req   = StockBarsRequest(symbol_or_symbols=symbol,
                                     timeframe=TimeFrame.Minute, start=start)
            bars  = _alpaca_data.get_stock_bars(req)
            df    = bars.df.reset_index()
            if "symbol" in df.columns:
                df = df[df["symbol"] == symbol]
            if not df.empty:
                price = float(df["close"].iloc[-1])
                log.info("Alpaca bar close %s = %.4f", symbol, price)
                return price
        except Exception as exc:
            log.warning("Alpaca bar price failed for %s: %s", symbol, exc)

    return None


def _simulate_price(entry_price: float, hours_held: float) -> float:
    """
    Simulate a price for dry-run mode using a simple random walk seeded
    by the entry price and time held. Deterministic for the same inputs.
    """
    import math
    # Simulate ~15% annualised vol, daily drift ~0
    vol_per_hour = 0.15 / math.sqrt(252 * 6.5)   # 6.5 trading hours/day
    # Use hours_held as a deterministic seed offset
    drift = vol_per_hour * hours_held * 0.1        # slight drift
    noise = vol_per_hour * math.sin(hours_held * 1.7) * hours_held ** 0.5
    return round(entry_price * (1 + drift + noise), 4)


def _compute_signal(
    symbol: str,
    parquet_path: str,
    current_price: float,
    signal_column: str = "momentum_5d",
    data_spec: dict | None = None,
) -> float | None:
    """
    Recompute the signal value using live bars (IBKR or parquet fallback)
    plus the current price appended as the latest bar.

    Data sourcing (priority order):
      1. IBKR reqHistoricalData using the LLM-derived data_spec
         (fetches exactly the right bar type / size / lookback for this signal)
      2. Parquet file fallback (same as before — used when IBKR unavailable)

    Signal computation:
      1. Exec the signal_formula from signal_package.json  ← handles any signal
      2. Hardcoded fallback for momentum_5d / momentum_10d / returns

    Returns None if data or formula is unavailable.
    """
    import pandas as pd
    import numpy as np

    # --- Fetch bars (IBKR or parquet) ---
    df = _fetch_ibkr_bars(symbol, data_spec or {}, parquet_path)
    if df is None or df.empty:
        return None

    try:
        # Filter to this symbol if multi-symbol parquet
        if "symbol" in df.columns:
            df = df[df["symbol"] == symbol].copy()
        else:
            df = df.copy()

        # Ensure sorted by date / time
        date_col = "date" if "date" in df.columns else (
            "timestamp" if "timestamp" in df.columns else df.columns[0]
        )
        df = df.sort_values(date_col).reset_index(drop=True)

        price_col = "close" if "close" in df.columns else "price"

        # Append current live price as a new row so the formula sees it
        last_row = df.iloc[-1].to_dict()
        last_row[price_col] = current_price
        df = pd.concat([df, pd.DataFrame([last_row])], ignore_index=True)

        # ----------------------------------------------------------------
        # Primary path: exec the formula from signal_package.json
        # This handles any signal — RSI, MACD, regime-filtered, LLM-custom
        # ----------------------------------------------------------------
        _SIGNAL_PKG_PATHS = [
            PROJECT_ROOT / "research"  / "outputs" / "signal_package.json",
            PROJECT_ROOT / "strategy"  / "outputs" / "signal_package.json",
        ]
        formula = None
        for pkg_path in _SIGNAL_PKG_PATHS:
            if pkg_path.exists():
                try:
                    pkg = json.loads(pkg_path.read_text())
                    if pkg.get("signal_column") == signal_column and pkg.get("signal_formula"):
                        formula = pkg["signal_formula"]
                        break
                except Exception:
                    pass

        if formula:
            exec_ns: dict = {"df": df, "pd": pd, "np": np}
            for stmt in formula.split(";"):
                stmt = stmt.strip()
                if stmt:
                    exec(stmt, exec_ns)  # noqa: S102
            df = exec_ns["df"]
            if signal_column in df.columns:
                val = df[signal_column].iloc[-1]
                if pd.notna(val):
                    log.info("Signal recomputed via formula  %s=%.6f", signal_column, float(val))
                    return round(float(val), 6)
            log.warning("Formula exec succeeded but column %s missing or NaN", signal_column)

        # ----------------------------------------------------------------
        # Fallback: hardcoded logic for simple signals (no package found)
        # ----------------------------------------------------------------
        prices = list(df[price_col].values)

        if "momentum" in signal_column and "5" in signal_column:
            if len(prices) >= 6:
                return round(float((prices[-1] - prices[-6]) / prices[-6]), 6)
        elif "momentum" in signal_column and "10" in signal_column:
            if len(prices) >= 11:
                return round(float((prices[-1] - prices[-11]) / prices[-11]), 6)
        elif "returns" in signal_column:
            if len(prices) >= 2:
                import math
                return round(float(math.log(prices[-1] / prices[-2])), 6)

        log.warning("Could not recompute signal %s — no formula and no hardcoded fallback", signal_column)
        return None

    except Exception as exc:
        log.warning("Could not recompute signal: %s", exc)
        return None


def _hours_since(iso_timestamp: str) -> float:
    """Return hours elapsed since an ISO timestamp."""
    try:
        then = datetime.fromisoformat(iso_timestamp.replace("Z", "+00:00"))
        now  = datetime.now(timezone.utc)
        return (now - then).total_seconds() / 3600
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Tool 1: start_monitor
# ---------------------------------------------------------------------------

@mcp.tool()
def start_monitor(
    symbol: str,
    entry_price: float,
    quantity: int,
    strategy_spec_path: str = "",
    parquet_path: str = "",
    signal_column: str = "momentum_5d",
    entry_signal_value: float = 0.0,
) -> dict:
    """
    Register a position to monitor after an order has been placed.

    Call this immediately after the execution agent confirms an order fill.
    Stores position metadata so subsequent get_position_health calls can
    compute health snapshots without requiring repeated context.

    Args:
        symbol:              Ticker symbol.
        entry_price:         Price at which the position was opened.
        quantity:            Number of shares held.
        strategy_spec_path:  Path to strategy_spec.json (for stop/take-profit params).
        parquet_path:        Path to market data parquet (for signal recomputation).
        signal_column:       Name of the signal column (e.g. "momentum_5d").
        entry_signal_value:  Signal value at the time of entry (for comparison).
    """
    log.info("=" * 60)
    log.info("TOOL: start_monitor  %s  qty=%d  entry=%.2f", symbol, quantity, entry_price)
    log.info("=" * 60)

    # Load strategy spec for stop/take-profit
    stop_loss_pct       = 0.05    # defaults
    take_profit_pct     = 0.10
    holding_period_days = 5

    if strategy_spec_path and Path(strategy_spec_path).exists():
        spec   = json.loads(Path(strategy_spec_path).read_text())
        params = spec.get("params", {})
        if params.get("stop_loss"):
            stop_loss_pct = float(params["stop_loss"])
        if params.get("take_profit"):
            take_profit_pct = float(params["take_profit"])
        if params.get("holding_period"):
            holding_period_days = int(params["holding_period"])

    # ------------------------------------------------------------------
    # Derive signal-specific IBKR data spec via LLM (one-time, on open)
    # Reads signal_formula from signal_package.json, asks NCSA what
    # IBKR historical data is needed to recompute it, stores the result.
    # ------------------------------------------------------------------
    # Resolve signal formula — check all sources in priority order:
    #  1. loop_result.json  (most up-to-date: carries final_signal_formula)
    #  2. signal_package.json from research / strategy outputs
    # ------------------------------------------------------------------
    formula = None

    _LOOP_RESULT_PATH = PROJECT_ROOT / "strategy" / "outputs" / "loop_result.json"
    if _LOOP_RESULT_PATH.exists():
        try:
            lr = json.loads(_LOOP_RESULT_PATH.read_text())
            if (lr.get("final_signal_column") == signal_column
                    and lr.get("final_signal_formula")):
                formula = lr["final_signal_formula"]
                log.info("Formula resolved from loop_result.json for '%s'", signal_column)
        except Exception:
            pass

    if not formula:
        _SIGNAL_PKG_PATHS = [
            PROJECT_ROOT / "research" / "outputs" / "signal_package.json",
            PROJECT_ROOT / "strategy" / "outputs" / "signal_package.json",
        ]
        for pkg_path in _SIGNAL_PKG_PATHS:
            if pkg_path.exists():
                try:
                    pkg = json.loads(pkg_path.read_text())
                    if pkg.get("signal_column") == signal_column and pkg.get("signal_formula"):
                        formula = pkg["signal_formula"]
                        log.info("Formula resolved from signal_package.json for '%s'", signal_column)
                        break
                except Exception:
                    pass

    log.info("Deriving IBKR data spec for signal=%s …", signal_column)
    data_spec = _derive_data_spec(formula or "", signal_column)
    log.info("Data spec: %s", data_spec)

    state = _load_state()
    state[symbol] = {
        "symbol":               symbol,
        "entry_price":          entry_price,
        "quantity":             quantity,
        "entry_timestamp":      datetime.now(timezone.utc).isoformat(),
        "stop_loss_pct":        stop_loss_pct,
        "take_profit_pct":      take_profit_pct,
        "holding_period_days":  holding_period_days,
        "signal_column":        signal_column,
        "signal_formula":       formula,
        "entry_signal_value":   entry_signal_value,
        "parquet_path":         parquet_path,
        "strategy_spec_path":   strategy_spec_path,
        "data_spec":            data_spec,   # ← stored once, reused every poll
        "last_check":           None,
        "n_checks":             0,
        "alert_history":        [],
    }
    _save_state(state)

    stop_price   = round(entry_price * (1 - stop_loss_pct), 4)
    target_price = round(entry_price * (1 + take_profit_pct), 4) if take_profit_pct else None

    log.info("Monitor registered: %s  stop=%.2f  target=%s  max_hold=%dd  data_spec=%s",
             symbol, stop_price, f"{target_price:.2f}" if target_price else "none",
             holding_period_days, data_spec.get("ibkr_duration"))

    return {
        "status":               "monitoring",
        "symbol":               symbol,
        "entry_price":          entry_price,
        "stop_loss_price":      stop_price,
        "take_profit_price":    target_price,
        "holding_period_days":  holding_period_days,
        "signal_column":        signal_column,
        "data_spec":            data_spec,
        "monitor_state_path":   str(_STATE_FILE),
        "poll_recommendation":  "Call get_position_health every 15 minutes during market hours (9:30am–4pm ET).",
    }


# ---------------------------------------------------------------------------
# Tool 2: get_position_health
# ---------------------------------------------------------------------------

@mcp.tool()
def get_position_health(symbol: str) -> dict:
    """
    Get a real-time health snapshot of a monitored position.

    Fetches current price from IBKR (or simulates), recomputes the signal
    value, and returns structured data the LLM should reason over to decide:
      HOLD        — position healthy, keep running
      WARN        — signal weakening or approaching stop, monitor closely
      EXIT_NOW    — stop loss hit, or strong signal reversal — close immediately
      RE_RESEARCH — market regime has fundamentally changed
      INGEST_MORE — need fresher data to make a confident decision

    The LLM makes the final routing decision — this tool only computes the facts.

    Args:
        symbol: Ticker to check.
    """
    log.info("TOOL: get_position_health  %s", symbol)

    state = _load_state()
    if symbol not in state:
        return {
            "status":  "error",
            "message": f"{symbol} is not being monitored. Call start_monitor first.",
        }

    pos = state[symbol]
    entry_price         = pos["entry_price"]
    quantity            = pos["quantity"]
    stop_loss_pct       = pos["stop_loss_pct"]
    take_profit_pct     = pos["take_profit_pct"]
    holding_period_days = pos["holding_period_days"]
    signal_column       = pos["signal_column"]
    entry_signal_value  = pos["entry_signal_value"]
    entry_ts            = pos["entry_timestamp"]
    parquet_path        = pos.get("parquet_path", "")
    data_spec           = pos.get("data_spec")   # LLM-derived at position open

    hours_held = _hours_since(entry_ts)
    days_held  = hours_held / 24.0

    # --- Get current price ---
    current_price = _get_live_price(symbol)
    price_source  = "ibkr_live"
    if current_price is None:
        current_price = _simulate_price(entry_price, hours_held)
        price_source  = "simulated"

    # --- P&L calculations ---
    unrealized_pnl     = quantity * (current_price - entry_price)
    unrealized_pnl_pct = (current_price - entry_price) / entry_price * 100

    # --- Stop / target levels ---
    stop_loss_price   = entry_price * (1 - stop_loss_pct)
    take_profit_price = entry_price * (1 + take_profit_pct) if take_profit_pct else None

    stop_loss_hit   = current_price <= stop_loss_price
    take_profit_hit = take_profit_price and current_price >= take_profit_price
    max_hold_hit    = days_held >= holding_period_days

    pct_to_stop    = (current_price - stop_loss_price) / entry_price * 100
    pct_to_target  = ((take_profit_price - current_price) / entry_price * 100) if take_profit_price else None

    # --- Signal health (uses LLM-derived data spec for IBKR bar fetch) ---
    current_signal = _compute_signal(
        symbol, parquet_path, current_price, signal_column, data_spec
    )
    signal_reversed = (
        current_signal is not None and
        entry_signal_value != 0 and
        (current_signal < 0) != (entry_signal_value < 0)
    )
    signal_weakened = (
        current_signal is not None and
        entry_signal_value != 0 and
        abs(current_signal) < abs(entry_signal_value) * 0.5
    )

    # --- Update state ---
    pos["last_check"]  = datetime.now(timezone.utc).isoformat()
    pos["n_checks"]   += 1
    _save_state(state)

    now_utc = datetime.now(timezone.utc)
    market_open  = now_utc.replace(hour=13, minute=30, second=0)   # 9:30am ET = 13:30 UTC
    market_close = now_utc.replace(hour=21, minute=0, second=0)    # 4:00pm ET = 21:00 UTC
    is_market_hours = market_open <= now_utc <= market_close and now_utc.weekday() < 5

    health_snapshot = {
        # Position facts
        "symbol":               symbol,
        "quantity":             quantity,
        "entry_price":          round(entry_price, 4),
        "current_price":        round(current_price, 4),
        "price_source":         price_source,
        "unrealized_pnl":       round(unrealized_pnl, 2),
        "unrealized_pnl_pct":   round(unrealized_pnl_pct, 3),

        # Time
        "hours_held":           round(hours_held, 1),
        "days_held":            round(days_held, 2),
        "holding_period_days":  holding_period_days,
        "days_remaining":       round(holding_period_days - days_held, 2),
        "max_hold_hit":         max_hold_hit,

        # Risk levels
        "stop_loss_price":      round(stop_loss_price, 4),
        "take_profit_price":    round(take_profit_price, 4) if take_profit_price else None,
        "stop_loss_hit":        stop_loss_hit,
        "take_profit_hit":      bool(take_profit_hit),
        "pct_to_stop_loss":     round(pct_to_stop, 3),
        "pct_to_take_profit":   round(pct_to_target, 3) if pct_to_target else None,

        # Signal state
        "signal_column":        signal_column,
        "entry_signal_value":   round(entry_signal_value, 6) if entry_signal_value else None,
        "current_signal_value": round(current_signal, 6) if current_signal is not None else None,
        "signal_reversed":      signal_reversed,
        "signal_weakened":      signal_weakened,
        "signal_data_available": current_signal is not None,

        # Context
        "is_market_hours":      is_market_hours,
        "n_checks_so_far":      pos["n_checks"],
        "last_check":           pos["last_check"],

        # Reasoning hints (facts only — LLM decides what to do)
        "flags": {
            "stop_loss_hit":         stop_loss_hit,
            "take_profit_hit":       bool(take_profit_hit),
            "max_holding_hit":       max_hold_hit,
            "signal_reversed":       signal_reversed,
            "signal_weakened":       signal_weakened,
            "approaching_stop":      pct_to_stop < 1.0,   # within 1% of stop
            "data_stale":            not current_signal is not None and parquet_path != "",
        },

        # Suggested questions for the LLM to answer
        "reasoning_questions": [
            f"Stop loss is at {stop_loss_price:.2f} and current price is {current_price:.2f} "
            f"({pct_to_stop:.2f}% buffer). Is the position at risk of hitting the stop?",

            f"The signal ({signal_column}) was {entry_signal_value:.4f} at entry and is now "
            f"{f'{current_signal:.4f}' if current_signal else 'unknown'}. "
            "Has the signal that justified entry reversed or degraded?",

            f"Position has been held for {days_held:.1f} of {holding_period_days} max days. "
            "Should we hold to the full period or exit early given current conditions?",

            "Given the unrealized P&L, stop distance, signal state, and time remaining: "
            "should we HOLD, WARN, EXIT_NOW, RE_RESEARCH, or INGEST_MORE?",
        ],
    }

    log.info("Health: %s  price=%.2f(%s)  pnl=%.2f%%  stop_hit=%s  signal_reversed=%s",
             symbol, current_price, price_source, unrealized_pnl_pct,
             stop_loss_hit, signal_reversed)

    return {"status": "success", **health_snapshot}


# ---------------------------------------------------------------------------
# Tool 3: stop_monitor
# ---------------------------------------------------------------------------

@mcp.tool()
def stop_monitor(symbol: str, reason: str = "") -> dict:
    """
    Remove a symbol from active monitoring (call after position is closed).

    Args:
        symbol: Ticker to stop monitoring.
        reason: Why monitoring ended (e.g. "stop_loss_hit", "take_profit_hit", "manual_close").
    """
    log.info("TOOL: stop_monitor  %s  reason=%s", symbol, reason or "(none)")

    state = _load_state()
    if symbol not in state:
        return {"status": "error", "message": f"{symbol} was not being monitored."}

    pos = state.pop(symbol)
    _save_state(state)

    hours = _hours_since(pos["entry_timestamp"])
    log.info("Monitor stopped: %s  held=%.1fh  checks=%d  reason=%s",
             symbol, hours, pos["n_checks"], reason)

    return {
        "status":        "stopped",
        "symbol":        symbol,
        "reason":        reason,
        "hours_held":    round(hours, 1),
        "total_checks":  pos["n_checks"],
        "entry_price":   pos["entry_price"],
    }


# ---------------------------------------------------------------------------
# Tool 4: get_all_monitors
# ---------------------------------------------------------------------------

@mcp.tool()
def get_all_monitors() -> dict:
    """
    Return the health snapshot of all actively monitored positions.

    Useful for the orchestrator to survey the full portfolio state at once.
    """
    log.info("TOOL: get_all_monitors")

    state = _load_state()
    if not state:
        return {"status": "success", "message": "No positions currently monitored.", "positions": {}}

    results = {}
    for symbol in state:
        results[symbol] = get_position_health(symbol)

    # Aggregate flags — any position needing attention?
    any_stop_hit   = any(r.get("stop_loss_hit", False) for r in results.values())
    any_reversed   = any(r.get("signal_reversed", False) for r in results.values())
    any_max_hold   = any(r.get("max_hold_hit", False) for r in results.values())

    return {
        "status":         "success",
        "n_monitored":    len(results),
        "positions":      results,
        "portfolio_flags": {
            "any_stop_hit":    any_stop_hit,
            "any_reversed":    any_reversed,
            "any_max_hold_hit": any_max_hold,
            "action_required": any_stop_hit or any_reversed or any_max_hold,
        },
    }


# ---------------------------------------------------------------------------
# Tool 5: run_autonomous_cycle
# ---------------------------------------------------------------------------

@mcp.tool()
def run_autonomous_cycle(symbol: str) -> dict:
    """
    Single iteration of the autonomous trading loop for a position.

    Fetches current health for `symbol`, evaluates all exit/routing conditions,
    and returns a structured action decision that the orchestrator should act on.

    Routing logic (in priority order):
      1. EXIT_NOW   — stop_loss_hit OR take_profit_hit OR signal strongly reversed
                       → orchestrator must call close_position, then stop_monitor
      2. RE_RESEARCH — max_hold_hit OR regime changed (signal reversed + data_stale)
                       → orchestrator must close, then re-run generate_signal +
                         run_strategy_loop + place_order if YES
      3. INGEST_MORE — data_stale and no signal value can be computed
                       → orchestrator must call ingest_data to refresh, then restart loop
      4. WARN        — approaching stop (within 30 % of stop distance) or signal weakening
                       → log and continue, no action required
      5. HOLD        — all clear, continue monitoring
      6. NO_POSITION — symbol not in monitor state (already closed or never started)

    Args:
        symbol: Ticker to evaluate (e.g. "WFC").

    Returns:
        dict with keys:
          action          : one of EXIT_NOW / RE_RESEARCH / INGEST_MORE / WARN / HOLD / NO_POSITION
          reason          : human-readable explanation
          health          : full get_position_health snapshot (may be None if NO_POSITION)
          next_steps      : list of MCP tool calls the orchestrator should make
          continue_loop   : bool — False when the loop should stop (position closed)
    """
    log.info("TOOL: run_autonomous_cycle  symbol=%s", symbol)

    symbol = symbol.upper()
    state  = _load_state()

    # ── Not being monitored ──────────────────────────────────────────────────
    if symbol not in state:
        return {
            "action":       "NO_POSITION",
            "reason":       f"{symbol} is not currently being monitored.",
            "health":       None,
            "next_steps":   [],
            "continue_loop": False,
        }

    # ── Get health snapshot ──────────────────────────────────────────────────
    health = get_position_health(symbol)

    stop_hit    = health.get("stop_loss_hit",   False)
    tp_hit      = health.get("take_profit_hit", False)
    sig_rev     = health.get("signal_reversed", False)
    max_hold    = health.get("max_hold_hit",    False)
    data_stale  = health.get("data_stale",      False)
    unrealized  = health.get("unrealized_pnl",  0.0) or 0.0
    signal_val  = health.get("current_signal_value")
    signal_col  = health.get("signal_column", "")
    entry_sig   = health.get("entry_signal_value") or 0.0
    pct_to_stop = health.get("pct_to_stop_loss")
    pct_to_tp   = health.get("pct_to_take_profit")

    # ── Read exit_threshold from loop_result.json (strategy's own rule) ──────
    # When the strategy loop backtested on daily data but the monitor's signal
    # is computed on intraday (1-min) bars, use intraday_exit_threshold instead
    # (pre-scaled ~1/50 of the daily threshold) so exits aren't immediately
    # triggered by the scale mismatch.
    _exit_threshold = None
    try:
        _lr_path = PROJECT_ROOT / "strategy" / "outputs" / "loop_result.json"
        if _lr_path.exists():
            _lr = json.loads(_lr_path.read_text())

            # Detect if the monitored parquet is intraday (1-min / 5-min etc.)
            _monitored_parquet = _state.get("parquet_path", "")
            _parquet_is_intraday = any(
                tag in _monitored_parquet.lower()
                for tag in ("1min", "1m_", "_1m.", "5min", "5m_", "_5m.", "intraday")
            )

            if _parquet_is_intraday and _lr.get("intraday_exit_threshold") is not None:
                _exit_threshold = _lr["intraday_exit_threshold"]
                log.info("EXIT THRESHOLD: using intraday scale  %.7f  (parquet=%s)",
                         _exit_threshold, _monitored_parquet)
            else:
                _exit_threshold = (_lr.get("best_params") or {}).get("exit_threshold")
                log.info("EXIT THRESHOLD: using daily scale  %s", _exit_threshold)
    except Exception:
        pass

    # ── Signal-driven exit check ─────────────────────────────────────────────
    # Fires BEFORE hard stop so the system can exit on signal alone
    signal_exit        = False
    signal_exit_reason = ""

    if not data_stale:
        # 1. Regime-filtered signal → NaN means market is in ADVERSE regime
        if "regime_filtered" in signal_col and signal_val is None:
            signal_exit        = True
            signal_exit_reason = (f"Regime filter masked signal — market in ADVERSE regime. "
                                  f"P&L: ${unrealized:.2f}.")

        # 2. Signal crossed below strategy's own exit_threshold
        elif signal_val is not None and _exit_threshold is not None:
            if signal_val < _exit_threshold:
                signal_exit        = True
                signal_exit_reason = (f"Signal {signal_val:.4f} crossed below exit threshold "
                                      f"{_exit_threshold:.4f}. P&L: ${unrealized:.2f}.")

        # 3. Signal strongly negative regardless of threshold (fallback: < -0.08)
        elif signal_val is not None and signal_val < -0.08:
            signal_exit        = True
            signal_exit_reason = (f"Signal strongly negative ({signal_val:.4f} < -0.08). "
                                  f"P&L: ${unrealized:.2f}.")

    # ── Priority 1: Hard exit triggers ──────────────────────────────────────
    if stop_hit or tp_hit or signal_exit:
        trigger = ("stop_loss"   if stop_hit   else
                   "take_profit" if tp_hit     else
                   "signal_exit")
        trigger = "stop_loss" if stop_hit else "take_profit"
        reason = (signal_exit_reason if signal_exit
                  else f"{trigger.replace('_', ' ')} hit for {symbol}. P&L: ${unrealized:.2f}.")
        log.info("EXIT_NOW: %s  trigger=%s  pnl=%.2f", symbol, trigger, unrealized)
        result = {
            "action":  "EXIT_NOW",
            "reason":  reason,
            "health":  health,
            "next_steps": [
                f"close_position('{symbol}')  # execution-agent",
                f"stop_monitor('{symbol}', reason='{trigger}')  # monitor-agent",
            ],
            "continue_loop": False,
        }

    # ── Priority 2: Regime change / max hold ────────────────────────────────
    elif max_hold or (sig_rev and data_stale):
        trigger = "max_hold_period" if max_hold else "signal_reversed_and_data_stale"
        log.info("RE_RESEARCH: %s  trigger=%s", symbol, trigger)
        result = {
            "action":  "RE_RESEARCH",
            "reason":  (
                f"{'Max hold period reached' if max_hold else 'Signal reversed with stale data'} "
                f"for {symbol}. Current P&L: ${unrealized:.2f}. "
                "Close position and re-run the full research→strategy pipeline."
            ),
            "health":  health,
            "next_steps": [
                f"close_position('{symbol}')  # execution-agent",
                f"stop_monitor('{symbol}', reason='{trigger}')  # monitor-agent",
                "get_latest_parquet('WFC')  # ingestion-agent → get parquet path",
                "generate_signal(parquet_path, 'WFC', '1min')  # research-agent",
                "run_strategy_loop(dataset_path, signal_path)  # strategy-agent",
                "get_loop_result()  # strategy-agent → if YES: place_order()",
            ],
            "continue_loop": False,
        }

    # ── Priority 3: Data too stale to compute signal ─────────────────────────
    elif data_stale and signal_val is None:
        log.info("INGEST_MORE: %s  data_stale=True, signal_val=None", symbol)
        result = {
            "action":  "INGEST_MORE",
            "reason":  f"Cannot compute signal for {symbol} — live data unavailable and parquet is stale.",
            "health":  health,
            "next_steps": [
                "ingest_data('WFC')  # ingestion-agent → refresh parquet",
                "start_monitor(symbol, signal_column, ...)  # monitor-agent → restart with fresh data",
            ],
            "continue_loop": True,
        }

    else:
        # ── Priority 4: Warn ─────────────────────────────────────────────────
        warn_reasons = []
        if pct_to_stop is not None and 0 < pct_to_stop < 5.0:
            warn_reasons.append(f"approaching stop-loss ({pct_to_stop:.2f}% away)")
        if sig_rev:
            warn_reasons.append("signal has reversed direction")
        if data_stale:
            warn_reasons.append("live data is stale (using cached bars)")

        if warn_reasons:
            log.info("WARN: %s  reasons=%s", symbol, warn_reasons)
            result = {
                "action":  "WARN",
                "reason":  f"{symbol} warrants attention: {'; '.join(warn_reasons)}. P&L: ${unrealized:.2f}.",
                "health":  health,
                "next_steps": [],
                "continue_loop": True,
            }
        else:
            # ── Priority 5: All clear ─────────────────────────────────────────
            log.info("HOLD: %s  pnl=%.2f  signal=%s", symbol, unrealized, signal_val)
            result = {
                "action":  "HOLD",
                "reason":  f"{symbol} is healthy. P&L: ${unrealized:.2f}. Signal: {signal_val}.",
                "health":  health,
                "next_steps": [],
                "continue_loop": True,
            }

    # ── Log every cycle to autonomous_cycle_log.json ─────────────────────────
    _append_cycle_log({
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "symbol":        symbol,
        "action":        result["action"],
        "reason":        result["reason"],
        "price":         health.get("current_price"),
        "unrealized_pnl": health.get("unrealized_pnl"),
        "signal_value":  health.get("current_signal_value"),
        "data_stale":    health.get("flags", {}).get("data_stale"),
        "continue_loop": result["continue_loop"],
    })

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
