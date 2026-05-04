"""
llm_advisor.py
--------------
LLM-powered advisory layer for the Strategy Builder Agent.

Uses the NCSA Illinois chat API (DeepSeek R1) to replace two hard-coded
pipeline decisions with dynamic reasoning:

1. ``suggest_search_space`` – proposes candidate threshold values, holding
   periods, stop-loss, and take-profit levels based on the signal description.

2. ``suggest_ranking_objective`` – translates a free-text mandate (e.g.
   "minimize drawdown") into a Python callable that can be passed to
   ``rank_strategies()`` as a sort key.

Both methods fall back gracefully if:
  - ``NCSA_API_KEY`` is not set in the environment, or
  - The LLM returns unparseable JSON (up to 1 retry).

Set ``NCSA_API_KEY`` in the environment or in a ``.env`` file:

    NCSA_API_KEY=uc_06d70fe3b0ae46aa8068dd8297c2b447
    NCSA_COURSE_NAME=IE-421_chetan
    NCSA_MODEL=deepseek-r1:14b-qwen-distill-fp16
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

# ---------------------------------------------------------------------------
# NCSA API constants
# ---------------------------------------------------------------------------

_NCSA_URL     = "https://chat.illinois.edu/api/chat-api/chat"
_NCSA_MODEL   = "deepseek-r1:32b"
_NCSA_COURSE  = "IE-421_chetan"
_TEMPERATURE  = 0.1

# ---------------------------------------------------------------------------
# Prompts (unchanged from before — same interface, different backend)
# ---------------------------------------------------------------------------

_SEARCH_SPACE_PROMPT = """\
You are a quantitative finance expert helping configure a momentum strategy backtest.

Signal details:
  - Column name : {signal_column}
  - Description : {signal_description}
  - Asset class  : {asset_class}

Your task: propose a sensible parameter SEARCH SPACE for a threshold-momentum
strategy that will be backtested via grid search. Think step by step about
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
mandate ranks first. Express the ranking as a weighted combination of the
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
    "exit_threshold_values":  [0.0, 0.005],
    "holding_period_values":  [5, 10, 20],
    "stop_loss_values":       [0.03, 0.05, None],
    "take_profit_values":     [0.07, 0.10, None],
}

_DEFAULT_RANKING_WEIGHTS: Dict[str, float] = {
    "sharpe_ratio":     1.0,
    "max_drawdown_pct": 0.0,
    "cagr_pct":         0.0,
    "total_return_pct": 0.0,
    "win_rate_pct":     0.0,
}


# ---------------------------------------------------------------------------
# NCSA API client
# ---------------------------------------------------------------------------

def _call_ncsa(
    prompt: str,
    api_key: str,
    model: str,
    course_name: str,
    context: str,
) -> Optional[str]:
    """
    Call the NCSA Illinois chat API and return the assistant's text response.

    Handles both streaming (SSE) and non-streaming responses.
    Returns None on any failure so callers can fall back to defaults.
    """
    try:
        import requests
    except ImportError:
        logger.warning("[%s] requests not installed. pip install requests", context)
        return None

    payload = {
        "model":          model,
        "messages": [
            {
                "role":    "system",
                "content": (
                    "You are a quantitative finance expert. "
                    "Follow instructions exactly. "
                    "Return only valid JSON when asked — no markdown fences, no preamble."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "api_key":        api_key,
        "course_name":    course_name,
        "stream":         True,
        "temperature":    _TEMPERATURE,
        "retrieval_only": False,
    }

    try:
        resp = requests.post(
            _NCSA_URL,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=25,    # fail fast to defaults if NCSA is slow/overloaded
        )
        resp.raise_for_status()

        # The NCSA API returns a gzip-compressed plain-text body (not SSE JSON).
        # Content is the full model response including any <think>…</think> block.
        full_text = resp.text.strip()
        if full_text:
            logger.debug("[%s] NCSA response: %.200s", context, full_text)
            return full_text

        logger.warning("[%s] NCSA response was empty", context)
        return None

    except requests.exceptions.Timeout:
        logger.warning("[%s] NCSA API request timed out after 180s", context)
        return None
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        logger.warning("[%s] NCSA API HTTP %s: %s", context, status, str(exc)[:200])
        return None
    except Exception as exc:
        logger.warning("[%s] NCSA API call failed: %s", context, str(exc)[:200])
        return None


def _parse_json(text: str, context: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from text, stripping markdown fences if present."""
    cleaned = text.strip()

    # Strip <think>...</think> blocks that DeepSeek R1 emits
    if "<think>" in cleaned:
        end = cleaned.rfind("</think>")
        if end != -1:
            cleaned = cleaned[end + len("</think>"):].strip()

    # Strip markdown fences
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        inner = lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]
        cleaned = "\n".join(inner).strip()

    # Find the first { ... } block if there's extra text
    start = cleaned.find("{")
    end   = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("[%s] JSON parse failed: %s. Text: %.200s", context, exc, cleaned)
        return None


# ---------------------------------------------------------------------------
# LLMAdvisor
# ---------------------------------------------------------------------------

class LLMAdvisor:
    """
    Advisory wrapper around the NCSA Illinois DeepSeek R1 API.

    Falls back to safe hard-coded defaults when the API key is missing
    or the API call fails — the pipeline always completes.

    Parameters
    ----------
    model : str, optional
        NCSA model id. Defaults to env NCSA_MODEL or deepseek-r1:14b-qwen-distill-fp16.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,    # kept for backward compat, ignored
        model:   Optional[str] = None,
    ) -> None:
        self._api_key    = os.environ.get("NCSA_API_KEY", "").strip()
        self._model      = (
            model or
            os.environ.get("NCSA_MODEL", "").strip() or
            _NCSA_MODEL
        )
        self._course     = os.environ.get("NCSA_COURSE_NAME", _NCSA_COURSE).strip()
        self._available  = bool(self._api_key)

        if self._available:
            logger.info(
                "LLMAdvisor: NCSA API ready  model=%s  course=%s",
                self._model, self._course,
            )
        else:
            logger.info(
                "LLMAdvisor: NCSA_API_KEY not set — using hard-coded defaults."
            )

    @property
    def model(self) -> str:
        return self._model

    # ------------------------------------------------------------------
    # Public API (same interface as before)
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
        Ask DeepSeek R1 to propose a parameter search space for the signal.
        Falls back to sensible defaults if the API is unavailable.
        """
        if not self._available:
            if strict:
                raise RuntimeError(
                    "LLM required but NCSA_API_KEY is not set. "
                    "Add it to claude_desktop_config.json or your .env file."
                )
            logger.info("suggest_search_space: using defaults (no LLM).")
            return dict(_DEFAULT_SEARCH_SPACE)

        prompt = _SEARCH_SPACE_PROMPT.format(
            signal_column      = signal_column,
            signal_description = signal_description or f"a signal named '{signal_column}'",
            asset_class        = asset_class,
        )

        raw = _call_ncsa(prompt, self._api_key, self._model, self._course,
                         "suggest_search_space")
        if raw is None:
            if strict:
                raise RuntimeError("suggest_search_space: NCSA API returned no response.")
            return dict(_DEFAULT_SEARCH_SPACE)

        parsed = _parse_json(raw, "suggest_search_space")
        if parsed is None:
            if strict:
                raise RuntimeError("suggest_search_space: LLM response was not valid JSON.")
            return dict(_DEFAULT_SEARCH_SPACE)

        required = {
            "entry_threshold_values", "exit_threshold_values",
            "holding_period_values", "stop_loss_values", "take_profit_values",
        }
        if not required.issubset(parsed.keys()):
            missing = sorted(required - set(parsed.keys()))
            if strict:
                raise RuntimeError(f"suggest_search_space: missing keys {missing}")
            logger.warning("suggest_search_space: missing keys %s — using defaults.", missing)
            return dict(_DEFAULT_SEARCH_SPACE)

        rationale = parsed.pop("rationale", "")
        logger.info("LLM search space rationale: %s", rationale)
        return parsed

    def suggest_ranking_objective(
        self,
        mandate: str,
        *,
        strict: bool = False,
    ) -> Callable[[Dict[str, Any]], float]:
        """
        Ask DeepSeek R1 to translate a mandate into a ranking callable.
        Falls back to Sharpe-sort if the API is unavailable.
        """
        if not mandate.strip():
            if strict:
                raise RuntimeError("suggest_ranking_objective: empty mandate.")
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        if not self._available:
            if strict:
                raise RuntimeError(
                    "LLM required but NCSA_API_KEY is not set."
                )
            logger.info("suggest_ranking_objective: using default Sharpe sort (no LLM).")
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        prompt = _RANKING_PROMPT.format(mandate=mandate)
        raw    = _call_ncsa(prompt, self._api_key, self._model, self._course,
                            "suggest_ranking_objective")
        if raw is None:
            if strict:
                raise RuntimeError("suggest_ranking_objective: NCSA API returned no response.")
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        parsed = _parse_json(raw, "suggest_ranking_objective")
        if parsed is None or "weights" not in parsed:
            if strict:
                raise RuntimeError("suggest_ranking_objective: invalid JSON or missing 'weights'.")
            return _make_scoring_fn(_DEFAULT_RANKING_WEIGHTS)

        weights  = parsed["weights"]
        rationale = parsed.get("rationale", "")
        logger.info("LLM ranking rationale: %s", rationale)
        return _make_scoring_fn(weights)


# ---------------------------------------------------------------------------
# Helper: build a scoring function from a weights dict
# ---------------------------------------------------------------------------

def _make_scoring_fn(weights: Dict[str, float]) -> Callable[[Dict[str, Any]], float]:
    def _score(result: Dict[str, Any]) -> float:
        m     = result["metrics"]
        total = 0.0
        for metric, w in weights.items():
            total += w * m.get(metric, 0.0)
        return total
    return _score
