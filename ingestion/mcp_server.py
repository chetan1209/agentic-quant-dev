"""
ingestion/mcp_server.py
-----------------------
MCP server wrapping the IEX data ingestion pipeline.

Tools:
    ingest_data           — download + parse + convert IEX pcaps to parquet
    get_latest_parquet    — return path to most recent parquet for a ticker
    check_data_freshness  — check if local data is recent enough for live trading

The full ingestion pipeline requires a running Vagrant VM (Linux tools:
gunzip, tcpdump). When the VM is unavailable, the MCP falls back gracefully
to checking for existing parquet files without attempting a new download.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

INGESTION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT  = INGESTION_DIR.parent
sys.path.insert(0, str(INGESTION_DIR))

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = INGESTION_DIR / "outputs"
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
log = logging.getLogger("ingestion-mcp")

mcp = FastMCP("ingestion-agent")

# Parquet output directory (matches ingestion/run_pipeline.py default)
_PARQUET_DIR  = INGESTION_DIR / "parquet_files"
# Also check project-root parquet_files/ for files checked in from ingestion branch
_ROOT_PARQUET_DIR = PROJECT_ROOT / "parquet_files"
_STRATEGY_SAMPLE = PROJECT_ROOT / "strategy" / "examples" / "sample_data.parquet"


# ---------------------------------------------------------------------------
# Helper: check if Vagrant VM is reachable
# ---------------------------------------------------------------------------

def _vagrant_available() -> bool:
    """Check if `vagrant status` shows a running VM in the ingestion dir."""
    try:
        result = subprocess.run(
            ["vagrant", "status", "--machine-readable"],
            cwd=str(INGESTION_DIR),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "running" in result.stdout
    except Exception:
        return False


def _find_parquets(ticker: str) -> list[Path]:
    """Find all parquet files for a given ticker.

    Searches:
    1. ingestion/parquet_files/ — primary output directory
    2. <project_root>/parquet_files/ — files checked in from ingestion branch

    Handles naming conventions:
    - TICKER.parquet
    - TICKER_trades.parquet
    - TICKER_book_updates.parquet
    - TICKER_trades_YYYYMMDD.parquet  (dated, from ingestion branch)
    - TICKER_ohlcv.parquet            (pre-aggregated OHLCV)
    """
    found = []
    for search_dir in [_PARQUET_DIR, _ROOT_PARQUET_DIR]:
        search_dir.mkdir(parents=True, exist_ok=True)
        # Fixed-name patterns
        for pattern in [
            f"{ticker}.parquet",
            f"{ticker}_trades.parquet",
            f"{ticker}_book_updates.parquet",
            f"{ticker}_ohlcv.parquet",
            f"{ticker}_daily.parquet",
            f"{ticker}_1min.parquet",
            f"{ticker}_alpaca_1min.parquet",
            f"{ticker}_ohlcv_1min.parquet",
        ]:
            path = search_dir / pattern
            if path.exists():
                found.append(path)
        # Dated patterns: TICKER_trades_YYYYMMDD.parquet
        for path in sorted(search_dir.glob(f"{ticker}_trades_????????.parquet")):
            if path not in found:
                found.append(path)
    return found


# ---------------------------------------------------------------------------
# Tool 1: ingest_data
# ---------------------------------------------------------------------------

@mcp.tool()
def ingest_data(
    tickers: str,
    start_date: str = "",
    end_date: str = "",
) -> dict:
    """
    Download, parse, and convert IEX DEEP data to parquet files.

    Runs the full pipeline: download pcaps → parse with tcpdump → build parquet.
    Requires the Vagrant VM to be running. If unavailable, returns instructions.

    Args:
        tickers:    Comma-separated ticker symbols (e.g. "AAPL,MSFT,GOOG").
        start_date: Start date in YYYY-MM-DD format. Defaults to yesterday.
        end_date:   End date in YYYY-MM-DD format. Defaults to yesterday.
    """
    log.info("=" * 60)
    log.info("TOOL: ingest_data  tickers=%s  %s → %s", tickers, start_date, end_date)
    log.info("=" * 60)

    # Default to yesterday (IEX historical data lags by 1 day)
    yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = start_date or yesterday
    end_date   = end_date   or yesterday

    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if not ticker_list:
        return {"status": "error", "message": "No valid tickers provided."}

    # Check Vagrant
    if not _vagrant_available():
        log.warning("Vagrant VM not running — skipping download")
        return {
            "status": "vagrant_unavailable",
            "message": (
                "The IEX ingestion pipeline requires a running Vagrant VM. "
                "Start it with: cd ingestion && vagrant up\n"
                "Then re-run ingest_data. In the meantime, use get_latest_parquet "
                "to check if existing data is available."
            ),
            "tickers":    ticker_list,
            "start_date": start_date,
            "end_date":   end_date,
            "workaround": "Use strategy/examples/sample_data.parquet for testing.",
        }

    # Run the pipeline inside the VM via vagrant ssh
    tickers_arg = ",".join(ticker_list)
    cmd = [
        "vagrant", "ssh", "--",
        f"cd /vagrant && python3 run_pipeline.py "
        f"--tickers {tickers_arg} "
        f"--start-date {start_date} "
        f"--end-date {end_date}"
    ]

    log.info("Running ingestion pipeline in Vagrant: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            cwd=str(INGESTION_DIR),
            capture_output=True,
            text=True,
            timeout=600,   # 10 min max
        )
        if result.returncode != 0:
            log.error("Ingestion failed: %s", result.stderr[-2000:])
            return {
                "status":  "error",
                "message": f"Ingestion pipeline failed:\n{result.stderr[-1000:]}",
            }
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": "Ingestion timed out after 10 minutes."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    # Collect output parquets
    produced = []
    for ticker in ticker_list:
        paths = _find_parquets(ticker)
        for p in paths:
            produced.append({
                "ticker":   ticker,
                "path":     str(p),
                "size_mb":  round(p.stat().st_size / 1_048_576, 2),
            })

    log.info("Ingestion complete. %d parquet files produced.", len(produced))

    return {
        "status":      "success",
        "tickers":     ticker_list,
        "start_date":  start_date,
        "end_date":    end_date,
        "parquet_files": produced,
        "parquet_dir": str(_PARQUET_DIR),
    }


# ---------------------------------------------------------------------------
# Tool 2: get_latest_parquet
# ---------------------------------------------------------------------------

@mcp.tool()
def get_latest_parquet(ticker: str = "") -> dict:
    """
    Return the path to the most recent parquet file for a ticker.

    Checks the ingestion parquet_files/ directory first, then falls back
    to the strategy agent's sample_data.parquet for testing.

    Args:
        ticker: Ticker symbol (e.g. "AAPL"). Empty = return all available tickers.
    """
    log.info("TOOL: get_latest_parquet  ticker=%s", ticker or "ALL")

    if not ticker:
        # Return all available parquets
        _PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        all_parquets = list(_PARQUET_DIR.glob("*.parquet"))
        if not all_parquets:
            # Fallback to sample data
            return {
                "status":      "fallback",
                "message":     "No ingested parquets found. Using sample data.",
                "parquet_path": str(_STRATEGY_SAMPLE),
                "is_sample":   True,
            }
        return {
            "status": "success",
            "available": [
                {
                    "path":       str(p),
                    "ticker":     p.stem.split("_")[0],
                    "size_mb":    round(p.stat().st_size / 1_048_576, 2),
                    "modified":   datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                }
                for p in sorted(all_parquets, key=lambda p: p.stat().st_mtime, reverse=True)
            ],
        }

    ticker = ticker.upper()
    paths  = _find_parquets(ticker)

    if paths:
        # Pick most recently modified
        best = max(paths, key=lambda p: p.stat().st_mtime)
        log.info("Found parquet for %s: %s", ticker, best)
        return {
            "status":       "success",
            "ticker":       ticker,
            "parquet_path": str(best),
            "size_mb":      round(best.stat().st_size / 1_048_576, 2),
            "modified":     datetime.fromtimestamp(best.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            "is_sample":    False,
        }

    # Fallback to sample data
    log.info("No parquet for %s — falling back to sample_data.parquet", ticker)
    return {
        "status":       "fallback",
        "message":      f"No parquet found for {ticker}. Falling back to sample data.",
        "parquet_path": str(_STRATEGY_SAMPLE),
        "is_sample":    True,
        "next_step":    "Run ingest_data to download real IEX data.",
    }


# ---------------------------------------------------------------------------
# Tool 3: check_data_freshness
# ---------------------------------------------------------------------------

@mcp.tool()
def check_data_freshness(ticker: str, max_age_days: int = 1) -> dict:
    """
    Check whether the local parquet data for a ticker is fresh enough for trading.

    For live/paper trading, data should be from today or yesterday.
    For backtesting, older data is acceptable.

    Args:
        ticker:       Ticker symbol to check.
        max_age_days: How many days old the data can be before it's considered stale.
    """
    log.info("TOOL: check_data_freshness  ticker=%s  max_age_days=%d", ticker, max_age_days)

    ticker = ticker.upper()
    paths  = _find_parquets(ticker)

    if not paths:
        # Check sample data as fallback
        if _STRATEGY_SAMPLE.exists():
            age_days = (datetime.now() - datetime.fromtimestamp(_STRATEGY_SAMPLE.stat().st_mtime)).days
            return {
                "status":     "stale_fallback",
                "ticker":     ticker,
                "parquet_path": str(_STRATEGY_SAMPLE),
                "age_days":   age_days,
                "fresh":      False,
                "is_sample":  True,
                "message":    f"No real data for {ticker}. Sample data is {age_days} days old.",
                "action":     "Run ingest_data to get fresh IEX data.",
            }
        return {
            "status":  "missing",
            "ticker":  ticker,
            "fresh":   False,
            "message": f"No data found for {ticker}.",
            "action":  "Run ingest_data.",
        }

    best     = max(paths, key=lambda p: p.stat().st_mtime)
    mod_time = datetime.fromtimestamp(best.stat().st_mtime)
    age_days = (datetime.now() - mod_time).days
    fresh    = age_days <= max_age_days

    log.info("Data for %s: age=%d days  fresh=%s", ticker, age_days, fresh)

    return {
        "status":       "success",
        "ticker":       ticker,
        "parquet_path": str(best),
        "age_days":     age_days,
        "fresh":        fresh,
        "last_modified": mod_time.strftime("%Y-%m-%d %H:%M"),
        "is_sample":    False,
        "action":       None if fresh else f"Run ingest_data to refresh data (current age: {age_days} days).",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
