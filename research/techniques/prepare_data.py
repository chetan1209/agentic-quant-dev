import pandas as pd
import numpy as np
from pathlib import Path


#Used to aggregate data by a specific resolution - "1s", "2s", "3s" etc.
def aggregate_data(path, resolution):
    """
    Convert parquet tick data to CSV and aggregate into time bars using packet_timestamp.

    Parameters
    ----------
    path : str
        Path to the parquet file.
    resolution : str
        Time resolution for aggregation (e.g. '1S', '2S', '5S', '1min').

    Returns
    -------
    pandas.DataFrame
        Aggregated dataframe containing OHLC, volume, and trade count.
    """

    parquet_path = Path(path)

    # Load parquet file
    df = pd.read_parquet(parquet_path)

    # Convert parquet to CSV
    csv_path = parquet_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)

    # Convert packet timestamp to datetime
    df["timestamp"] = pd.to_datetime(df["packet_timestamp"], unit="ns")

    # Sort by time
    df = df.sort_values("timestamp")

    # Set timestamp as index
    df = df.set_index("timestamp")

    # Aggregate into time bars
    aggregated = df.resample(resolution).agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        trade_count=("price", "count")
    )

    # Forward fill price values where no trades occur
    aggregated["close"] = aggregated["close"].ffill()
    aggregated["open"] = aggregated["open"].fillna(aggregated["close"])
    aggregated["high"] = aggregated["high"].fillna(aggregated["close"])
    aggregated["low"] = aggregated["low"].fillna(aggregated["close"])

    # Fill volume and trade count
    aggregated["volume"] = aggregated["volume"].fillna(0)
    aggregated["trade_count"] = aggregated["trade_count"].fillna(0)

    # Remove leading NaN rows
    aggregated = aggregated.dropna(subset=["close"])

    
    # Save aggregated data
    #aggregated_csv = parquet_path.with_name(f"{parquet_path.stem}_{resolution}_aggregated.csv")
    #aggregated.reset_index().to_csv(aggregated_csv, index=False)

    return aggregated.reset_index()



#used to compute log returns
def compute_returns(df : pd.DataFrame ):
    df['returns'] = np.log(df['close'] / df['close'].shift(1))
    return df


#used to compute volume imbalance
def compute_volume_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate volume imbalance per bar using the close location value (CLV).
    CLV approximates what fraction of volume was buyer- vs seller-initiated.

    buy_vol  = volume * (close - low)  / (high - low)
    sell_vol = volume - buy_vol
    imbalance = (buy_vol - sell_vol) / volume  in [-1, 1]
    """
    hl = df['high'] - df['low']
    clv = np.where(hl > 0, (df['close'] - df['low']) / hl, 0.5)  # 0.5 when high == low
    buy_vol = df['volume'] * clv
    sell_vol = df['volume'] - buy_vol
    total = df['volume'].replace(0, np.nan)
    df['volume_imbalance'] = (buy_vol - sell_vol) / total  # NaN when no trades
    return df


def compute_trade_intensity(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """
    Trade intensity: number of trades per bar, smoothed with a rolling mean.

    trade_count is already the number of trades in each bar (from aggregate_data).
    The rolling mean gives a local baseline of activity.
    """
    df['trade_intensity'] = df['trade_count'].rolling(window, min_periods=1).mean()
    return df


def compute_volatility(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Rolling realised volatility: std of log returns over a rolling window.
    Requires compute_returns to have been called first.
    """
    if 'returns' not in df.columns:
        raise ValueError("'returns' column missing — call compute_returns first.")
    df['volatility'] = df['returns'].rolling(window, min_periods=2).std()
    return df


#IMPORTANT : This is not the actual computation of kyle's lambda
def compute_price_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Price impact per bar: absolute log return per unit of volume traded.
    Approximates Kyle's lambda at the bar level.

    price_impact = |return| / volume
    Bars with no volume get NaN (no trades, no impact to measure).
    Requires compute_returns to have been called first.
    """
    if 'returns' not in df.columns:
        raise ValueError("'returns' column missing — call compute_returns first.")
    vol = df['volume'].replace(0, np.nan)
    df['price_impact'] = df['returns'].abs() / vol
    return df


def compute_signed_volume(df: pd.DataFrame) -> pd.DataFrame:
    """
    Signed volume using the tick rule: direction is inferred from the price change.

      +1  if close > prev_close  (uptick  → buyer-initiated)
      -1  if close < prev_close  (downtick → seller-initiated)
       0  (no change) → carry forward the last known direction

    signed_volume = direction * volume
    """
    delta = df['close'].diff()
    direction = np.sign(delta)
    # carry forward last non-zero direction; fill any leading NaNs with 0
    direction = direction.replace(0, np.nan).ffill().fillna(0).astype(int)
    df['signed_volume'] = direction * df['volume']
    return df


def driver():
    path = "/Users/advaitgaur/Desktop/IE-421-project/SPY.parquet"
    resol = "3min"
    df = aggregate_data(path, resol)
    df = compute_returns(df)
    df = compute_volume_imbalance(df)
    df = compute_trade_intensity(df)
    df = compute_volatility(df)
    df = compute_price_impact(df)
    df = compute_signed_volume(df)
    return df


        