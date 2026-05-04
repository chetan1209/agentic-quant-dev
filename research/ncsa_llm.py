"""
ncsa_llm.py
-----------
Shared NCSA Illinois LLM client for the research pipeline.

Replaces langchain_anthropic in A1, A2, A3 — no Anthropic API key needed.
The NCSA API returns a gzip-compressed plain-text response (not SSE JSON).
<think>...</think> blocks from reasoning models are stripped before parsing.
"""
from __future__ import annotations

import json
import logging
import os
import requests
from typing import Any, Optional, Type

from pydantic import BaseModel

log = logging.getLogger("ncsa-llm")

_URL    = "https://chat.illinois.edu/api/chat-api/chat"
_SYSTEM = (
    "You are a quantitative finance expert and Python programmer. "
    "Follow all instructions exactly. "
    "When asked to return JSON, return ONLY valid JSON — "
    "no markdown fences, no preamble, no explanation outside the JSON."
)


# ---------------------------------------------------------------------------
# Credentials (read from env at call time so patching in tests works)
# ---------------------------------------------------------------------------

def _creds() -> dict:
    return {
        "api_key":     os.environ.get("NCSA_API_KEY", ""),
        "model":       os.environ.get("NCSA_MODEL", "deepseek-r1:32b"),
        "course_name": os.environ.get("NCSA_COURSE_NAME", "IE-421_chetan"),
    }


# ---------------------------------------------------------------------------
# Raw API caller
# ---------------------------------------------------------------------------

def call_ncsa(prompt: str, context: str = "") -> Optional[str]:
    """
    Call the NCSA chat API and return the model's full text response.
    Returns None on any failure.
    """
    c = _creds()
    if not c["api_key"]:
        log.warning("[%s] NCSA_API_KEY not set — skipping LLM call", context)
        return None

    payload = {
        "model":          c["model"],
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        "api_key":        c["api_key"],
        "course_name":    c["course_name"],
        "stream":         True,
        "temperature":    0.1,
        "retrieval_only": False,
    }

    try:
        resp = requests.post(
            _URL,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=180,
        )
        resp.raise_for_status()
        text = resp.text.strip()
        if text:
            log.debug("[%s] NCSA response (first 300 chars): %s", context, text[:300])
            return text
        log.warning("[%s] NCSA returned empty response", context)
        return None

    except requests.exceptions.Timeout:
        log.warning("[%s] NCSA timed out after 180 s", context)
        return None
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        log.warning("[%s] NCSA HTTP %s: %s", context, status, str(exc)[:200])
        return None
    except Exception as exc:
        log.warning("[%s] NCSA call failed: %s", context, str(exc)[:200])
        return None


# ---------------------------------------------------------------------------
# JSON parser
# ---------------------------------------------------------------------------

def parse_json(text: str, context: str = "") -> Optional[Any]:
    """
    Strip <think>...</think> and markdown fences, then parse JSON.
    Handles both top-level objects ({}) and arrays ([]).
    """
    cleaned = text.strip()

    # Strip reasoning block
    if "<think>" in cleaned:
        end = cleaned.rfind("</think>")
        if end != -1:
            cleaned = cleaned[end + len("</think>"):].strip()

    # Strip markdown fences
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        inner = lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]
        cleaned = "\n".join(inner).strip()

    # Find the outermost JSON object or array
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        s = cleaned.find(start_char)
        e = cleaned.rfind(end_char)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(cleaned[s : e + 1])
            except json.JSONDecodeError:
                pass

    log.warning("[%s] Could not parse JSON from: %.300s", context, cleaned)
    return None


# ---------------------------------------------------------------------------
# Structured-output helper
# ---------------------------------------------------------------------------

def ncsa_structured(
    schema: Type[BaseModel],
    prompt: str,
    context: str = "",
    retries: int = 1,
) -> Optional[BaseModel]:
    """
    Call NCSA and parse the response into a Pydantic model.

    Appends the JSON schema to the prompt so the model knows the expected format.
    Retries once on parse / validation failure before returning None.
    """
    schema_hint = json.dumps(schema.model_json_schema(), indent=2)
    full_prompt = (
        f"{prompt}\n\n"
        f"Return ONLY valid JSON matching this schema exactly "
        f"(no markdown, no explanation, no text outside the JSON):\n"
        f"{schema_hint}"
    )

    for attempt in range(retries + 1):
        raw = call_ncsa(full_prompt, context=context)
        if raw is None:
            continue
        parsed = parse_json(raw, context=context)
        if parsed is None:
            log.warning("[%s] JSON parse failed on attempt %d", context, attempt + 1)
            continue
        try:
            if isinstance(parsed, dict):
                return schema(**parsed)
            return schema.model_validate(parsed)
        except Exception as exc:
            log.warning(
                "[%s] Pydantic validation failed (attempt %d): %s",
                context, attempt + 1, str(exc)[:300],
            )

    log.error("[%s] ncsa_structured failed after %d attempts", context, retries + 1)
    return None
