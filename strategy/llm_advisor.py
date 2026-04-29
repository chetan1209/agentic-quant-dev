"""
llm_advisor.py
--------------
LLM-powered advisory layer for the Strategy Builder Agent.

Uses the Google Gemini API (``google-genai`` SDK) to replace two hard-coded
pipeline decisions with dynamic reasoning:

1. ``suggest_search_space`` – proposes candidate threshold values, holding
   periods, stop-loss, and take-profit levels based on the signal description.

2. ``suggest_ranking_objective`` – translates a free-text mandate (e.g.
   "minimize drawdown") into a Python callable that can be passed to
   ``rank_strategies()`` as a sort key.

Both methods fall back gracefully if:
  - ``GEMINI_API_KEY`` is not set in the environment, or
  - The LLM returns unparseable JSON (up to 1 retry).

Set ``GEMINI_API_KEY`` either in the environment or in a ``.env`` file in
the project root (same directory as ``main.py``). The ``.env`` file is loaded
automatically via ``python-dotenv`` when this module is imported.

Example ``.env``::

    GEMINI_API_KEY=your-key-here
    GEMINI_MODEL=gemini-2.0-flash
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)


def _brief_api_error(exc: BaseException) -> str:
    """
    Short message for Gemini / HTTP failures so logs and CLI are not flooded
    with multi-kilobyte JSON error payloads.
    """
    s = str(exc)
    low = s.lower()
    if (
        "429" in s
        or "resource_exhausted" in low
        or "quota exceeded" in low
        or "too many requests" in low
    ):
        return (
            "Gemini quota or rate limit exceeded (HTTP 429). "
            "Wait and retry, check billing / tier, or try another model. "
            "https://ai.google.dev/gemini-api/docs/rate-limits"
        )
    if len(s) > 480:
        return s[:480] + "…"
    return s


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODEL = "gemini-2.0-flash"

_SEARCH_SPACE_PROMPT = """\
You are a quantitative finance expert helping configure a momentum strategy backtest.

Signal details:
  - Column name : {signal_column}
  - Description : {signal_description}
  - Asset class  : {asset_class}

Your task: propose a sensible parameter SEARCH SPACE for a threshold-momentum
strategy that will be backtested via grid search.  Think step by step about
the typical value range of this signal, then propose candidate values.

Return ONLY a valid JSON object — no markdown, no explanation — with exactly
these keys:

{{
  "entry_threshold_values": [<list of 3-5 floats>],
  "exit_threshold_values":  [<list of 2-4 floats>],
  "holding_period_values":  [<list of 3-5 positive ints>],
  "stop_loss_values":       [<list of 2-4 floats or nulls>],
  "take_profit_values":     [<list of 2-4 floats or nulls>],
  "rationale":              "<one sentence explaining the choices>"
}}

Rules:
- entry_threshold > exit_threshold for every pair.
- stop_loss values should be positive fractions (e.g. 0.03 = 3% loss).
- take_profit values should be positive fractions (e.g. 0.10 = 10% gain).
- Include null in stop_loss_values and take_profit_values to allow disabled risk controls.
"""

_RANKING_PROMPT = """\
You are a quantitative portfolio manager.

A strategy backtest produced results with these available metrics:
  total_return_pct, cagr_pct, sharpe_ratio, max_drawdown_pct,
  win_rate_pct, total_trades, avg_trade_pnl_pct

Investor mandate: "{mandate}"

Your task: decide how to rank strategies so that the BEST strategy for this
mandate ranks first.  Express the ranking as a weighted combination of the
available metrics.

Return ONLY a valid JSON object — no markdown, no explanation:

{{
  "weights": {{
    "sharpe_ratio":       <float, can be negative to penalise>,
    "max_drawdown_pct":   <float, negative = minimise drawdown>,
    "cagr_pct":           <float>,
    "total_return_pct":   <float>,
    "win_rate_pct":       <float>
  }},
  "rationale": "<one sentence>"
}}

Rules:
- Weights can be positive (maximise) or negative (minimise).
- They do not need to sum to 1.
- Omit a metric by setting its weight to 0.
- At least one metric must have a non-zero weight.
"""

# ---------------------------------------------------------------------------
# Safe defaults (used when LLM is unavailable)
# ---------------------------------------------------------------------------

_DEFAULT_SEARCH_SPACE: Dict[str, Any] = {
    "entry_threshold_values": [0.01, 0.02, 0.03],
    "exit_threshold_values": [0.0, 0.005],
    "holding_period_values": [5, 10, 20],
    "stop_loss_values": [0.03, 0.05, None],
    "take_profit_values": [0.07, 0.10, None],
}

_DEFAULT_RANKING_WEIGHTS: Dict[str, float] = {
    "sharpe_ratio": 1.0,
    "max_drawdown_pct": 0.0,
    "cagr_pct": 0.0,
    "total_return_pct": 0.0,
    "win_rate_pct": 0.0,
}


# ---------------------------------------------------------------------------
# LLMAdvisor
# ---------------------------------------------------------------------------

class LLMAdvisor:
    """
    Advisory wrapper around the Gemini API.

    Parameters
    ----------
    api_key : str, optional
        Gemini API key.  Falls back to the ``GEMINI_API_KEY`` environment
        variable.  If neither is provided both methods return safe defaults.
    model : str, optional
        Gemini model id (e.g. ``gemini-2.0-flash``).  If omitted, uses
        ``GEMINI_MODEL`` from the environment, then ``gemini-2.0-flash``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        resolved = (model or os.environ.get("GEMINI_MODEL") or _MODEL).strip()
        self._model = resolved if resolved else _MODEL
        self._client = None  # lazy-init

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if resolved_key:
            try:
                from google import genai  # type: ignore
                self._client = genai.Client(api_key=resolved_key)
                logger.debug(
                    "LLMAdvisor: Gemini client initialised (model=%s)", self._model
                )
            except ImportError:
                logger.warning(
                    "LLMAdvisor: google-genai not installed. "
                    "Install with: pip install google-genai"
                )
        else:
            logger.info(
                "LLMAdvisor: GEMINI_API_KEY not set – using hard-coded defaults."
            )

    @property
    def model(self) -> str:
        """Resolved Gemini model id used for ``generate_content``."""
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def suggest_search_space(
        self,
        signal_column: str,
        signal_description: str = "",
        asset_class: str = "equities",
        *,
        strict: bool = False,
    ) -> Dict[str, Any]:
        """
        Ask Gemini to propose a parameter search space for the given signal.

        Parameters
        ----------
        signal_column : str
            Name of the signal column (e.g. ``'momentum_5d'``).
        signal_description : str
            Free-text description of what the signal represents.
        asset_class : str
            Asset class context (e.g. ``'equities'``, ``'crypto'``).
        strict : bool
            If True, raise ``RuntimeError`` when Gemini is unavailable or the
            response is unusable instead of falling back to defaults.

        Returns
        -------
        dict
            Keys: ``entry_threshold_values``, ``exit_threshold_values``,
            ``holding_period_values``, ``stop_loss_values``,
            ``take_profit_values``.  Compatible with ``SignalPackage``.
        """
        if self._client is None:
            if strict:
                raise RuntimeError(
                    "LLM is required but Gemini is not available. "
                    "Set GEMINI_API_KEY, install google-genai, and ensure .env is loaded."
                )
            logger.info("suggest_search_space: using default search space (no LLM).")
            return dict(_DEFAULT_SEARCH_SPACE)

        prompt = _SEARCH_SPACE_PROMPT.format(
            signal_column=signal_column,
            signal_description=signal_description or f"a signal named '{signal_column}'",
            asset_class=asset_class,
        )

        raw = self._call_llm(prompt, context="suggest_search_space", strict=strict)
        if raw is None:
            if strict:
                raise RuntimeError(
                    "suggest_search_space: Gemini returned no usable text."
                )
            return dict(_DEFAULT_SEARCH_SPACE)

        parsed = self._parse_json(raw, context="suggest_search_space")
        if parsed is None:
            if strict:
                raise RuntimeError(
                    "suggest_search_space: LLM response was not valid JSON."
                )
            return dict(_DEFAULT_SEARCH_SPACE)

        # Validate required keys
        required = {
            "entry_threshold_values",
            "exit_threshold_values",
            "holding_period_values",
            "stop_loss_values",
            "take_profit_values",
        }
        if not required.issubset(parsed.keys()):
            if strict:
                raise RuntimeError(
                    "suggest_search_space: LLM JSON missing required keys: "
                    f"{sorted(required - set(parsed.keys()))}"
                )
            logger.warning(
                "suggest_search_space: LLM response missing required keys. "
                "Using defaults."
            )
            return dict(_DEFAULT_SEARCH_SPACE)

        rationale = parsed.pop("rationale", "")
        logger.info("LLM search space rationale: %s", rationale)
        logger.debug("LLM suggested search space: %s", parsed)
        return parsed

    def suggest_ranking_objective(
        self,
        mandate: str,
        *,
        strict: bool = False,
    ) -> Callable[[Dict[str, Any]], float]:
        """
        Ask Gemini to translate a mandate into a ranking callable.

        Parameters
        ----------
        mandate : str
            Free-text investment objective, e.g. ``"minimize drawdown"``.
        strict : bool
            If True, raise when the mandate is empty, Gemini is unavailable,
            or the response cannot be parsed into metric weights.

        Returns
        -------
        callable
            A function ``fn(result_dict) -> float`` suitable as a sort key
            for ``rank_strategies()``.  Higher score = better rank.
        """
        if not mandate.strip():
            if strict:
                raise RuntimeError(
                    "suggest_ranking_objective: empty mandate while LLM is required."
                )
            logger.info(
                "suggest_ranking_objective: empty mandate – using default Sharpe sort."
            )
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        if self._client is None:
            if strict:
                raise RuntimeError(
                    "LLM is required but Gemini is not available. "
                    "Set GEMINI_API_KEY and install google-genai."
                )
            logger.info(
                "suggest_ranking_objective: no LLM – using default Sharpe sort."
            )
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        prompt = _RANKING_PROMPT.format(mandate=mandate)
        raw = self._call_llm(prompt, context="suggest_ranking_objective", strict=strict)
        if raw is None:
            if strict:
                raise RuntimeError(
                    "suggest_ranking_objective: Gemini returned no usable text."
                )
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        parsed = self._parse_json(raw, context="suggest_ranking_objective")
        if parsed is None or "weights" not in parsed:
            if strict:
                raise RuntimeError(
                    "suggest_ranking_objective: LLM response was not valid JSON "
                    "or missing 'weights'."
                )
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        weights = parsed["weights"]
        if strict:
            if not isinstance(weights, dict) or not weights:
                raise RuntimeError(
                    "suggest_ranking_objective: 'weights' must be a non-empty object."
                )
            numeric_weights = []
            for k, v in weights.items():
                if v is None:
                    raise RuntimeError(
                        f"suggest_ranking_objective: weight for {k!r} must be numeric."
                    )
                try:
                    numeric_weights.append(float(v))
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"suggest_ranking_objective: invalid weight for {k!r}: {v!r}"
                    ) from exc
            if not any(w != 0.0 for w in numeric_weights):
                raise RuntimeError(
                    "suggest_ranking_objective: at least one non-zero weight is required."
                )

        rationale = parsed.get("rationale", "")
        logger.info("LLM ranking rationale: %s", rationale)
        logger.debug("LLM ranking weights: %s", weights)
        return _make_scoring_fn(weights)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call_llm(
        self,
        prompt: str,
        context: str,
        *,
        strict: bool = False,
    ) -> Optional[str]:
        """Call Gemini and return the raw text response, or None on failure."""
        client = self._client
        if client is None:
            return None
        try:
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
            )
            raw_text = response.text
            if raw_text is None:
                if strict:
                    raise RuntimeError(
                        f"[{context}] Gemini returned no text (blocked or empty response)."
                    )
                logger.warning(
                    "[%s] LLM returned empty text. Using defaults.", context
                )
                return None
            text = raw_text.strip()
            logger.debug("[%s] Raw LLM response:\n%s", context, text)
            return text
        except Exception as exc:
            brief = _brief_api_error(exc)
            if strict:
                raise RuntimeError(f"[{context}] {brief}") from exc
            logger.warning(
                "[%s] LLM call failed: %s. Using defaults.", context, brief
            )
            logger.debug("[%s] Full exception: %r", context, exc)
            return None

    def _parse_json(self, text: str, context: str) -> Optional[Dict[str, Any]]:
        """
        Parse JSON from ``text``, stripping markdown fences if present.
        Retries once after stripping fences.
        """
        # Strip markdown fences
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            # Remove first and last fence lines
            inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            cleaned = "\n".join(inner).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.warning(
                "[%s] JSON parse failed: %s. Raw text: %.200s",
                context, exc, cleaned,
            )
            return None


# ---------------------------------------------------------------------------
# Helper: build a scoring function from a weights dict
# ---------------------------------------------------------------------------

def _make_scoring_fn(weights: Dict[str, float]) -> Callable[[Dict[str, Any]], float]:
    """
    Return a callable that computes a scalar score for a result dict using
    the provided metric weights.

    ``max_drawdown_pct`` is stored as a positive number, so a negative weight
    correctly penalises larger drawdowns.
    """
    def _score(result: Dict[str, Any]) -> float:
        m = result["metrics"]
        total = 0.0
        for metric, w in weights.items():
            value = m.get(metric, 0.0)
            # Drawdown is positive; negative weight means "lower is better"
            total += w * value
        return total

    return _score
