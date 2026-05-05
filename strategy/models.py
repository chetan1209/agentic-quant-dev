"""
models.py
---------
Typed dataclasses for all inputs and outputs of the Strategy Builder Agent.

All classes use Python's built-in dataclasses module so no third-party
dependencies are required.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# INPUTS
# ---------------------------------------------------------------------------

@dataclass
class SignalPackage:
    """
    Describes the signal used to drive trade decisions and the parameter
    search space for the threshold_momentum template.

    Attributes
    ----------
    signal_column : str
        Name of the column in the dataset that contains the pre-computed
        signal values (e.g. 'momentum_5d').
    entry_threshold_values : List[float]
        Candidate entry thresholds. A long position is opened when the
        signal exceeds this value.
    exit_threshold_values : List[float]
        Candidate exit thresholds. An open position is closed when the
        signal drops below this value.
    holding_period_values : List[int]
        Candidate maximum holding periods (in bars/days).
    stop_loss_values : List[Optional[float]]
        Candidate stop-loss levels as a fraction of entry price
        (e.g. 0.05 → 5 %). None disables stop-loss.
    take_profit_values : List[Optional[float]]
        Candidate take-profit levels as a fraction of entry price.
        None disables take-profit.
    """

    signal_column: str
    entry_threshold_values: List[float]
    exit_threshold_values: List[float]
    holding_period_values: List[int]
    stop_loss_values: List[Optional[float]] = field(default_factory=lambda: [None])
    take_profit_values: List[Optional[float]] = field(default_factory=lambda: [None])
    signal_formula: Optional[str] = None   # Python snippet; assigns df[signal_column]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SignalPackage":
        """Create a SignalPackage from a plain dictionary."""
        return cls(
            signal_column=data["signal_column"],
            entry_threshold_values=data["entry_threshold_values"],
            exit_threshold_values=data["exit_threshold_values"],
            holding_period_values=data["holding_period_values"],
            stop_loss_values=data.get("stop_loss_values", [None]),
            take_profit_values=data.get("take_profit_values", [None]),
            signal_formula=data.get("signal_formula"),
        )

    @classmethod
    def from_json(cls, path: str) -> "SignalPackage":
        """Load a SignalPackage from a JSON file."""
        with open(path, "r") as fh:
            return cls.from_dict(json.load(fh))


@dataclass
class DatasetConfig:
    """
    Specifies where the processed market data lives and how to interpret it.

    Attributes
    ----------
    file_path : str
        Path to a .parquet or .csv file produced by upstream ingestion.
    date_column : str
        Name of the date/timestamp column.
    symbol_column : str
        Name of the ticker/symbol column.
    price_column : str
        Name of the price column used for backtesting (typically 'close').
    start_date : Optional[str]
        Inclusive start date filter ('YYYY-MM-DD'). None means no filter.
    end_date : Optional[str]
        Inclusive end date filter ('YYYY-MM-DD'). None means no filter.
    symbols : Optional[List[str]]
        Subset of symbols to use. None means all symbols in the dataset.
    """

    file_path: str
    date_column: str = "date"
    symbol_column: str = "symbol"
    price_column: str = "close"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    symbols: Optional[List[str]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetConfig":
        return cls(
            file_path=data["file_path"],
            date_column=data.get("date_column", "date"),
            symbol_column=data.get("symbol_column", "symbol"),
            price_column=data.get("price_column", "close"),
            start_date=data.get("start_date"),
            end_date=data.get("end_date"),
            symbols=data.get("symbols"),
        )

    @classmethod
    def from_json(cls, path: str) -> "DatasetConfig":
        with open(path, "r") as fh:
            return cls.from_dict(json.load(fh))


@dataclass
class Constraints:
    """
    Operational constraints for the backtest grid search.

    Attributes
    ----------
    max_strategies : int
        Maximum number of parameter combinations to evaluate.
    min_sharpe : float
        Strategies with Sharpe ratio below this value are filtered out.
    min_trades : int
        Strategies with fewer total trades than this are filtered out.
    initial_capital : float
        Starting portfolio value (in dollars).
    position_size_pct : float
        Fraction of current portfolio to allocate per position (0 < x ≤ 1).
    """

    max_strategies: int = 100
    min_sharpe: float = 0.0
    min_trades: int = 1
    initial_capital: float = 100_000.0
    position_size_pct: float = 0.1

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Constraints":
        return cls(
            max_strategies=data.get("max_strategies", 100),
            min_sharpe=data.get("min_sharpe", 0.0),
            min_trades=data.get("min_trades", 1),
            initial_capital=data.get("initial_capital", 100_000.0),
            position_size_pct=data.get("position_size_pct", 0.1),
        )

    @classmethod
    def from_json(cls, path: str) -> "Constraints":
        with open(path, "r") as fh:
            return cls.from_dict(json.load(fh))


# ---------------------------------------------------------------------------
# OUTPUTS
# ---------------------------------------------------------------------------

@dataclass
class StrategySpec:
    """
    The best-performing strategy configuration selected by the agent.

    Attributes
    ----------
    template_name : str
        Name of the strategy template (currently only 'threshold_momentum').
    params : Dict[str, Any]
        The exact parameter dictionary passed to the template.
    rank : int
        Rank among all evaluated strategies (1 = best).
    sharpe_ratio : float
        Out-of-sample Sharpe ratio of this strategy.
    """

    template_name: str
    params: Dict[str, Any]
    rank: int
    sharpe_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)


@dataclass
class BacktestReport:
    """
    Full backtest results for the best strategy.

    Attributes
    ----------
    strategy_spec : StrategySpec
        The strategy that generated these results.
    trade_log : List[Dict[str, Any]]
        One entry per closed trade with symbol, entry/exit dates, PnL, etc.
    equity_curve : Dict[str, float]
        Date-indexed portfolio value (date string → portfolio value).
    metrics : Dict[str, Any]
        Computed performance metrics (Sharpe, drawdown, CAGR, win rate, etc.).
    """

    strategy_spec: StrategySpec
    trade_log: List[Dict[str, Any]]
    equity_curve: Dict[str, float]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_spec": self.strategy_spec.to_dict(),
            "trade_log": self.trade_log,
            "equity_curve": self.equity_curve,
            "metrics": self.metrics,
        }

    def to_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)


@dataclass
class BacktestSummary:
    """
    Human-readable top-level summary of the strategy selection process.

    Attributes
    ----------
    total_strategies_evaluated : int
    strategies_passing_filters : int
    best_strategy_params : Dict[str, Any]
    best_metrics : Dict[str, Any]
    signal_column : str
    dataset_file : str
    generated_at : str
    """

    total_strategies_evaluated: int
    strategies_passing_filters: int
    best_strategy_params: Dict[str, Any]
    best_metrics: Dict[str, Any]
    signal_column: str
    dataset_file: str
    generated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)
