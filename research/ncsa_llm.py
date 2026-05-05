"""
ncsa_llm.py
-----------
Shared NCSA Illinois LLM client for the research pipeline.

Replaces langchain_anthropic in A1, A2, A3 — no Anthropic API key needed.

The NCSA API returns JSON: {"message": "...", "contexts": [...]}
We use stream=False so we get one complete JSON response we can parse.
<think>...</think> blocks from reasoning models are stripped before JSON parsing.

Environment variables (any of these names work for the API key):
  NCSA_API_KEY          - preferred
  NCSA_CHAT_API_KEY     - fallback (matches test_ncsa_chat_api.py naming)
  NCSA_MODEL            - model id (default: Qwen/Qwen2.5-VL-72B-Instruct)
  NCSA_COURSE_NAME      - course name (default: IE-421_chetan)
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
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
_DEFAULT_MODEL  = "Qwen/Qwen2.5-VL-72B-Instruct"
_DEFAULT_COURSE = "IE-421_chetan"
_TIMEOUT        = 300   # seconds — matches test_ncsa_chat_api.py


# ---------------------------------------------------------------------------
# Credentials (read from env at call time so patching in tests works)
# ---------------------------------------------------------------------------

def _creds() -> dict:
    # Support both env var names
    api_key = (
        os.environ.get("NCSA_API_KEY", "").strip()
        or os.environ.get("NCSA_CHAT_API_KEY", "").strip()
    )
    return {
        "api_key":     api_key,
        "model":       os.environ.get("NCSA_MODEL", "").strip() or _DEFAULT_MODEL,
        "course_name": os.environ.get("NCSA_COURSE_NAME", "").strip() or _DEFAULT_COURSE,
    }


# ---------------------------------------------------------------------------
# Response extractor — matches test_ncsa_chat_api.py `_extract_text_from_obj`
# ---------------------------------------------------------------------------

def _extract_text(obj: Any) -> Optional[str]:
    """Best-effort extract assistant text from a parsed JSON response object."""
    if not isinstance(obj, dict):
        return None

    # Illinois chat-api shape: {"message": "...", "contexts": [...]}
    top_msg = obj.get("message")
    if isinstance(top_msg, str) and top_msg.strip():
        return top_msg

    # OpenAI-compatible shape
    choices = obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        msg = c0.get("message")
        if isinstance(msg, dict):
            c = msg.get("content")
            if isinstance(c, str) and c:
                return c
        delta = c0.get("delta")
        if isinstance(delta, dict):
            c = delta.get("content")
            if isinstance(c, str) and c:
                return c

    # Generic fallback keys
    for key in ("response", "text", "content", "answer", "output", "result"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val

    # Nested message dict
    msg = obj.get("message")
    if isinstance(msg, dict):
        c = msg.get("content")
        if isinstance(c, str) and c:
            return c

    return None


# ---------------------------------------------------------------------------
# Raw API caller — urllib only (no requests dependency)
# ---------------------------------------------------------------------------

def call_ncsa(prompt: str, context: str = "") -> Optional[str]:
    """
    Call the NCSA chat API (non-streaming) and return the model's full text response.
    Returns None on any failure so callers can fall back to defaults.
    """
    c = _creds()
    if not c["api_key"]:
        log.warning("[%s] NCSA_API_KEY (or NCSA_CHAT_API_KEY) not set — skipping LLM call", context)
        return None

    payload = {
        "model":          c["model"],
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        "api_key":        c["api_key"],
        "course_name":    c["course_name"],
        "stream":         False,   # non-streaming: get one complete JSON response
        "temperature":    0.1,
        "retrieval_only": False,
    }

    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        _URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            raw_bytes = resp.read()

        raw = raw_bytes.decode("utf-8", errors="replace").strip()
        if not raw:
            log.warning("[%s] NCSA returned empty response body", context)
            return None

        # Parse the outer JSON envelope
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # Some gateway configs return plain text — use it directly
            log.debug("[%s] Response was not JSON, using as raw text", context)
            return raw

        if isinstance(obj, dict) and obj.get("error"):
            log.warning("[%s] NCSA error: %s", context, str(obj["error"])[:300])
            return None

        text = _extract_text(obj)
        if text:
            log.debug("[%s] NCSA response (first 300 chars): %s", context, text[:300])
            return text

        # Last resort: return the raw body so parse_json can try to find JSON in it
        log.warning("[%s] Could not extract text from response, returning raw JSON", context)
        return raw

    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        log.warning("[%s] NCSA HTTP %s: %s", context, exc.code, err_body[:300])
        return None
    except urllib.error.URLError as exc:
        log.warning("[%s] NCSA request failed: %s", context, str(exc)[:200])
        return None
    except TimeoutError:
        log.warning("[%s] NCSA timed out after %ds", context, _TIMEOUT)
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

    # Strip reasoning block (DeepSeek R1 style)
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
