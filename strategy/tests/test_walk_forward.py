"""Tests for walk_forward_evaluate.

Run from the strategy/ directory so the flat imports (`from models import ...`)
resolve, e.g.:

    cd strategy && python -m pytest tests/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STRATEGY_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STRATEGY_DIR))

from models import Constraints, DatasetConfig, SignalPackage  # noqa: E402
from templates import get_template  # noqa: E402
from evaluator import walk_forward_evaluate  # noqa: E402


def _make_dataset(n_days: int = 540, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    rows = []
    for sym in ("AAA", "BBB"):
        prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, size=n_days))
        momentum = pd.Series(prices).pct_change(5).fillna(0).to_numpy()
        for d, p, m in zip(dates, prices, momentum):
            rows.append({"date": d, "symbol": sym, "close": p, "momentum_5d": m})
    return pd.DataFrame(rows)


def _make_inputs():
    sp = SignalPackage(
        signal_column="momentum_5d",
        entry_threshold_values=[0.005, 0.01],
        exit_threshold_values=[0.0, 0.002],
        holding_period_values=[5, 10],
        stop_loss_values=[None, 0.05],
        take_profit_values=[None, 0.05],
    )
    constraints = Constraints(
        max_strategies=8,
        min_sharpe=-1e9,
        min_trades=0,
        initial_capital=100_000,
        position_size_pct=0.1,
    )
    dc = DatasetConfig(
        file_path="(in-memory)",
        date_column="date",
        symbol_column="symbol",
        price_column="close",
    )
    return sp, constraints, dc


def test_walk_forward_runs_multiple_windows():
    df = _make_dataset(n_days=540)
    sp, constraints, dc = _make_inputs()
    template = get_template("threshold_momentum")

    report = walk_forward_evaluate(
        df=df,
        template=template,
        signal_package=sp,
        constraints=constraints,
        dataset_config=dc,
        train_window_days=180,
        test_window_days=60,
    )

    assert report["config"]["n_windows"] >= 2
    assert len(report["windows"]) == report["config"]["n_windows"]
    for w in report["windows"]:
        assert w["train_end"] == w["test_start"]
        assert "chosen_params" in w and "oos_sharpe" in w


def test_walk_forward_test_segments_do_not_overlap_by_default():
    df = _make_dataset(n_days=540)
    sp, constraints, dc = _make_inputs()
    template = get_template("threshold_momentum")
    report = walk_forward_evaluate(
        df=df, template=template, signal_package=sp, constraints=constraints,
        dataset_config=dc, train_window_days=180, test_window_days=60,
    )
    starts = [pd.Timestamp(w["test_start"]) for w in report["windows"]]
    ends = [pd.Timestamp(w["test_end"]) for w in report["windows"]]
    for prev_end, next_start in zip(ends[:-1], starts[1:]):
        assert next_start >= prev_end


def test_walk_forward_aggregate_has_expected_keys():
    df = _make_dataset(n_days=540)
    sp, constraints, dc = _make_inputs()
    template = get_template("threshold_momentum")
    report = walk_forward_evaluate(
        df=df, template=template, signal_package=sp, constraints=constraints,
        dataset_config=dc, train_window_days=180, test_window_days=60,
    )
    agg = report["aggregate"]
    expected = {
        "n_windows", "mean_in_sample_sharpe", "mean_oos_sharpe",
        "stitched_oos_sharpe", "stitched_oos_total_return_pct",
        "stitched_oos_max_drawdown_pct", "stitched_oos_total_trades",
        "overfit_gap",
    }
    assert expected.issubset(agg.keys())


def test_walk_forward_raises_when_dataset_too_short():
    df = _make_dataset(n_days=120)
    sp, constraints, dc = _make_inputs()
    template = get_template("threshold_momentum")
    with pytest.raises(ValueError):
        walk_forward_evaluate(
            df=df, template=template, signal_package=sp, constraints=constraints,
            dataset_config=dc, train_window_days=180, test_window_days=60,
        )
