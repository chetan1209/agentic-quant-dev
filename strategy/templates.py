"""
templates.py
------------
Strategy templates for the Strategy Builder Agent.

Each template is a callable class with a ``generate_signals`` method that,
given a per-symbol price + signal DataFrame and a parameter dict, annotates
every row with:

    - ``signal``  : +1 (enter long), -1 (exit/stay flat), 0 (hold / no change)

Currently only one template is implemented: ``threshold_momentum``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Registry of all available templates
TEMPLATE_REGISTRY: Dict[str, type] = {}


def register_template(name: str):
    """Decorator that registers a template class under *name*."""
    def decorator(cls):
        TEMPLATE_REGISTRY[name] = cls
        cls.template_name = name
        return cls
    return decorator


def get_template(name: str) -> "BaseTemplate":
    """Retrieve an instantiated template by name.

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    """
    if name not in TEMPLATE_REGISTRY:
        raise ValueError(
            f"Unknown template '{name}'. "
            f"Available templates: {list(TEMPLATE_REGISTRY.keys())}"
        )
    return TEMPLATE_REGISTRY[name]()


class BaseTemplate:
    """Abstract base class for all strategy templates."""

    template_name: str = "base"

    def generate_signals(
        self,
        df: pd.DataFrame,
        params: Dict[str, Any],
        signal_column: str,
        price_column: str,
    ) -> pd.DataFrame:
        """
        Annotate *df* with entry/exit signals.

        Parameters
        ----------
        df : pd.DataFrame
            Single-symbol price + signal data, sorted ascending by date.
        params : dict
            Template-specific parameters (see subclass documentation).
        signal_column : str
            Name of the signal column in *df*.
        price_column : str
            Name of the price column in *df*.

        Returns
        -------
        pd.DataFrame
            A copy of *df* with an additional ``'action'`` column:
            ``'enter'``, ``'exit'``, or ``'hold'``.
        """
        raise NotImplementedError


@register_template("threshold_momentum")
class ThresholdMomentumTemplate(BaseTemplate):
    """
    Threshold Momentum Strategy Template
    =====================================

    Rules
    -----
    Entry (long):
        Open a position when ``signal_column > entry_threshold`` and no
        position is currently held.

    Exit (any of the following closes an open position):
        1. Signal drops below ``exit_threshold``.
        2. Position has been held for ``holding_period`` bars.
        3. Price has fallen ``stop_loss`` fraction from the entry price
           (e.g. 0.05 → stop out at a 5 % loss).
        4. Price has risen ``take_profit`` fraction from the entry price.

    Only one position per symbol at a time.

    Parameters (passed via *params* dict)
    ----------------------------------------
    entry_threshold : float
        Signal value above which we enter long.
    exit_threshold : float
        Signal value below which we exit an open position.
    holding_period : int
        Maximum number of bars to hold a position.
    stop_loss : float or None
        Maximum fractional loss before forced exit (None = disabled).
    take_profit : float or None
        Fractional gain that triggers a profit-take exit (None = disabled).
    """

    def generate_signals(
        self,
        df: pd.DataFrame,
        params: Dict[str, Any],
        signal_column: str,
        price_column: str,
    ) -> pd.DataFrame:
        """
        Generate entry/exit action labels for a single-symbol DataFrame.

        Returns
        -------
        pd.DataFrame
            Copy of *df* with new columns:
            - ``action`` : 'enter' | 'exit' | 'hold'
            - ``in_position`` : bool – whether a position is held at bar close
            - ``entry_price`` : float – price at which the current position was opened
            - ``bars_held`` : int – number of bars the position has been open
        """
        entry_threshold: float = params["entry_threshold"]
        exit_threshold: float = params["exit_threshold"]
        holding_period: int = int(params["holding_period"])
        stop_loss: Optional[float] = params.get("stop_loss")
        take_profit: Optional[float] = params.get("take_profit")

        df = df.copy()
        n = len(df)

        actions = ["hold"] * n
        in_position = False
        entry_price = 0.0
        bars_held = 0

        signal_vals = df[signal_column].values
        price_vals = df[price_column].values

        for i in range(n):
            sig = signal_vals[i]
            price = price_vals[i]

            if np.isnan(sig) or np.isnan(price):
                actions[i] = "hold"
                continue

            if in_position:
                bars_held += 1
                # Compute returns since entry
                ret = (price - entry_price) / entry_price if entry_price != 0 else 0.0

                should_exit = False
                if sig < exit_threshold:
                    should_exit = True
                elif bars_held >= holding_period:
                    should_exit = True
                elif stop_loss is not None and ret <= -abs(stop_loss):
                    should_exit = True
                elif take_profit is not None and ret >= abs(take_profit):
                    should_exit = True

                if should_exit:
                    actions[i] = "exit"
                    in_position = False
                    bars_held = 0
                    entry_price = 0.0
                else:
                    actions[i] = "hold"
            else:
                if sig > entry_threshold:
                    actions[i] = "enter"
                    in_position = True
                    entry_price = price
                    bars_held = 0
                else:
                    actions[i] = "hold"

        df["action"] = actions
        return df
