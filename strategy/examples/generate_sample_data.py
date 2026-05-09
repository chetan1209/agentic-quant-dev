"""
generate_sample_data.py
-----------------------
Generates a synthetic OHLCV + momentum_5d dataset saved as a Parquet file
so you can run the Strategy Builder Agent without real market data.

Run from the project root:
    python examples/generate_sample_data.py

Output: examples/sample_data.parquet
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ── Configuration ────────────────────────────────────────────────────────────
SYMBOLS = ["AAPL", "MSFT", "GOOG"]
START_DATE = "2022-01-01"
END_DATE = "2023-12-31"
INITIAL_PRICES = {"AAPL": 175.0, "MSFT": 310.0, "GOOG": 95.0}
ANNUAL_VOLATILITY = 0.30          # 30 % annualised vol
ANNUAL_DRIFT = 0.10               # 10 % annualised drift
TRADING_DAYS_PER_YEAR = 252
RANDOM_SEED = 2024
OUTPUT_PATH = Path(__file__).parent / "sample_data.parquet"
# ─────────────────────────────────────────────────────────────────────────────


def generate_ohlcv(
    symbol: str,
    dates: pd.DatetimeIndex,
    initial_price: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Simulate daily OHLCV data using a regime-switching GBM.

    The price process alternates between bull regimes (positive drift)
    and bear regimes (negative drift), making 5-day momentum signals
    genuinely informative rather than pure noise.

    Parameters
    ----------
    symbol       : ticker string
    dates        : business day index
    initial_price: starting close price
    rng          : numpy random generator for reproducibility

    Returns
    -------
    pd.DataFrame with columns: date, symbol, open, high, low, close, volume
    """
    n = len(dates)

    # ── Regime-switching parameters ──────────────────────────────────────
    BULL_DRIFT     =  0.25 / TRADING_DAYS_PER_YEAR   # +25% annualised
    BEAR_DRIFT     = -0.20 / TRADING_DAYS_PER_YEAR   # -20% annualised
    DAILY_VOL      =  0.18 / (TRADING_DAYS_PER_YEAR ** 0.5)
    # Average regime length: ~40–80 trading days
    PROB_SWITCH    =  1.0 / 60.0

    returns = np.zeros(n)
    in_bull = rng.random() > 0.5          # random starting regime

    for i in range(n):
        drift = BULL_DRIFT if in_bull else BEAR_DRIFT
        returns[i] = drift + DAILY_VOL * rng.standard_normal()
        # Stochastic regime transition
        if rng.random() < PROB_SWITCH:
            in_bull = not in_bull

    closes = initial_price * np.exp(np.cumsum(returns))

    # Synthesise OHLC around close
    day_range_pct = rng.uniform(0.004, 0.015, size=n)
    opens  = closes * (1 + rng.uniform(-0.003, 0.003, size=n))
    highs  = np.maximum(closes, opens) * (1 + day_range_pct)
    lows   = np.minimum(closes, opens) * (1 - day_range_pct)
    volumes = rng.integers(500_000, 5_000_000, size=n)

    return pd.DataFrame(
        {
            "date":   dates,
            "symbol": symbol,
            "open":   np.round(opens,  2),
            "high":   np.round(highs,  2),
            "low":    np.round(lows,   2),
            "close":  np.round(closes, 2),
            "volume": volumes,
        }
    )


def add_momentum_signal(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Compute a simple price-momentum signal over *window* bars.

        momentum_5d = (close_t - close_{t-window}) / close_{t-window}

    The first *window* rows per symbol will be NaN (handled by the backtester).
    """
    df = df.sort_values(["symbol", "date"]).copy()
    df["momentum_5d"] = (
        df.groupby("symbol")["close"]
        .transform(lambda s: s.pct_change(periods=window))
    )
    df["momentum_5d"] = df["momentum_5d"].round(6)
    return df


def main() -> None:
    print("Generating synthetic OHLCV + momentum_5d dataset …")

    rng = np.random.default_rng(seed=RANDOM_SEED)

    # Business-day date range
    dates = pd.bdate_range(start=START_DATE, end=END_DATE)

    frames = []
    for sym in SYMBOLS:
        frame = generate_ohlcv(
            symbol=sym,
            dates=dates,
            initial_price=INITIAL_PRICES[sym],
            rng=rng,
        )
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df = add_momentum_signal(df, window=5)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"\n✓  Saved {len(df):,} rows to: {OUTPUT_PATH}")
    print(f"   Symbols  : {', '.join(SYMBOLS)}")
    print(f"   Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"   Columns  : {list(df.columns)}")
    print(f"   Signal range: [{df['momentum_5d'].min():.4f}, {df['momentum_5d'].max():.4f}]")
    print("\nSample rows:")
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
