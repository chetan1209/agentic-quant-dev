"""
data_loader.py
--------------
Loads processed market data produced by upstream ingestion infrastructure.

Supports .parquet and .csv files.  Applies optional date-range and symbol
filters, then validates that all columns required by the chosen template are
present in the dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

from models import DatasetConfig

logger = logging.getLogger(__name__)


def load_dataset(
    config: DatasetConfig,
    required_columns: Optional[List[str]] = None,
    signal_formula: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load and pre-process a market data file according to *config*.

    Parameters
    ----------
    config : DatasetConfig
        Specifies file path, column names, date range, and symbol filter.
    required_columns : list of str, optional
        Extra column names that must be present after loading (e.g. the
        signal column). If any are missing a ``ValueError`` is raised.

    Returns
    -------
    pd.DataFrame
        Cleaned, filtered DataFrame sorted by (date, symbol).

    Raises
    ------
    FileNotFoundError
        If *config.file_path* does not exist.
    ValueError
        If the file extension is unsupported or required columns are missing.
    """
    path = Path(config.file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    logger.info("Loading dataset from %s", path)

    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. Expected .parquet or .csv."
        )

    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))

    # ------------------------------------------------------------------ #
    # Auto-detect IEX tick data and aggregate to daily OHLCV bars
    # Tick parquet has: packet_timestamp, price, size  (no 'date' column)
    # ------------------------------------------------------------------ #
    if config.date_column not in df.columns and "packet_timestamp" in df.columns:
        logger.info(
            "Detected raw tick data (packet_timestamp present, no '%s'). "
            "Aggregating to daily OHLCV bars...",
            config.date_column,
        )
        df["_ts"] = pd.to_datetime(df["packet_timestamp"])
        df = df.set_index("_ts").sort_index()

        price_col  = "price"  if "price"  in df.columns else df.select_dtypes("number").columns[0]
        volume_col = "size"   if "size"   in df.columns else None

        agg: dict = {
            "open":  (price_col, "first"),
            "high":  (price_col, "max"),
            "low":   (price_col, "min"),
            "close": (price_col, "last"),
        }
        if volume_col:
            agg["volume"] = (volume_col, "sum")

        ohlcv = df.resample("1D").agg(**agg).dropna(subset=["open"])
        ohlcv = ohlcv.reset_index().rename(columns={"_ts": config.date_column})

        # Carry over the symbol column if available
        if "symbol" in df.columns:
            sym = df["symbol"].iloc[0]
            ohlcv["symbol"] = sym

        df = ohlcv
        logger.info(
            "Aggregated to %d daily bars: %s → %s",
            len(df),
            df[config.date_column].min(),
            df[config.date_column].max(),
        )

    # ------------------------------------------------------------------ #
    # Normalise the date column
    # ------------------------------------------------------------------ #
    if config.date_column not in df.columns:
        raise ValueError(
            f"Date column '{config.date_column}' not found in dataset. "
            f"Available columns: {list(df.columns)}"
        )

    df[config.date_column] = pd.to_datetime(df[config.date_column])

    # ------------------------------------------------------------------ #
    # Date-range filter
    # ------------------------------------------------------------------ #
    if config.start_date:
        start = pd.Timestamp(config.start_date)
        df = df[df[config.date_column] >= start]
        logger.debug("After start_date filter: %d rows", len(df))

    if config.end_date:
        end = pd.Timestamp(config.end_date)
        df = df[df[config.date_column] <= end]
        logger.debug("After end_date filter: %d rows", len(df))

    # ------------------------------------------------------------------ #
    # Symbol filter
    # ------------------------------------------------------------------ #
    if config.symbols:
        if config.symbol_column not in df.columns:
            raise ValueError(
                f"Symbol column '{config.symbol_column}' not found in dataset."
            )
        df = df[df[config.symbol_column].isin(config.symbols)]
        logger.debug("After symbol filter: %d rows", len(df))

    # ------------------------------------------------------------------ #
    # Auto-compute signal column from formula if missing
    # ------------------------------------------------------------------ #
    if signal_formula and required_columns:
        missing_signals = [c for c in required_columns if c not in df.columns]
        if missing_signals:
            logger.info(
                "Signal column(s) %s not in dataset — computing via signal_formula ...",
                missing_signals,
            )
            try:
                import numpy as np  # noqa: F401 — available in formula namespace
                exec(signal_formula, {"df": df, "pd": pd, "np": np})  # noqa: S102
                logger.info(
                    "Signal formula executed OK. Columns now: %s", list(df.columns)
                )
            except Exception as exc:
                raise ValueError(
                    f"signal_formula failed to compute column(s) {missing_signals}: {exc}\n"
                    f"Formula: {signal_formula}"
                ) from exc

    # ------------------------------------------------------------------ #
    # Mandatory column validation
    # ------------------------------------------------------------------ #
    mandatory = {config.date_column, config.price_column}
    if config.symbol_column in df.columns:
        mandatory.add(config.symbol_column)

    if required_columns:
        mandatory.update(required_columns)

    missing = mandatory - set(df.columns)
    if missing:
        raise ValueError(
            f"Required columns missing from dataset: {sorted(missing)}. "
            f"Available: {sorted(df.columns)}"
        )

    # ------------------------------------------------------------------ #
    # Sort and reset index
    # ------------------------------------------------------------------ #
    sort_keys = [config.date_column]
    if config.symbol_column in df.columns:
        sort_keys = [config.symbol_column, config.date_column]

    df = df.sort_values(sort_keys).reset_index(drop=True)

    logger.info("Dataset ready: %d rows across %d symbols",
                len(df),
                df[config.symbol_column].nunique() if config.symbol_column in df.columns else 1)

    return df


def get_symbols(df: pd.DataFrame, symbol_column: str) -> List[str]:
    """Return the sorted list of unique symbols in the dataset."""
    if symbol_column not in df.columns:
        return ["UNKNOWN"]
    return sorted(df[symbol_column].unique().tolist())
