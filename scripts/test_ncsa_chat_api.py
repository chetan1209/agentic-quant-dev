#!/usr/bin/env python3
"""
Smoke test / Q&A helper for Illinois NCSA chat API (chat.illinois.edu).
Stdlib only (no requests). Put your key in repo-root .env (gitignored):

  NCSA_CHAT_API_KEY=uc_...

Then ask a question (stdout is the model reply):

  python3 scripts/test_ncsa_chat_api.py "What is the capital of France?"

Or pass the question via env:

  NCSA_QUESTION="Explain softmax in one sentence" python3 scripts/test_ncsa_chat_api.py

Flags:
  --stream          Stream tokens to stdout as they arrive (default: off = one response).
  --verbose         Log URL / HTTP status to stderr.
  -q TEXT           Same as a positional question.
  -h, --help        Show help.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    """Populate os.environ from KEY=VALUE lines (no extra deps; does not override existing vars)."""
    if not path.is_file():
        return
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].lstrip()
        if "=" not in s:
            continue
        key, _, rest = s.partition("=")
        key = key.strip()
        if not key:
            continue
        val = rest.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val


_load_env_file(_REPO_ROOT / ".env")

URL = "https://chat.illinois.edu/api/chat-api/chat"


def _extract_text_from_obj(obj: Any) -> str | None:
    """Best-effort extract assistant text from one JSON object."""
    if not isinstance(obj, dict):
        return None

    # Illinois chat-api shape: {"message": "...", "contexts": [...]}
    top_msg = obj.get("message")
    if isinstance(top_msg, str) and top_msg.strip():
        return top_msg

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

    for key in ("response", "text", "content", "answer", "output", "result"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val

    msg = obj.get("message")
    if isinstance(msg, dict):
        c = msg.get("content")
        if isinstance(c, str) and c:
            return c

    return None


def _parse_sse_data_line(line: str) -> Any | None:
    s = line.strip()
    if not s.startswith("data:"):
        return None
    payload = s[5:].strip()
    if payload in ("", "[DONE]"):
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _stream_collect(resp) -> tuple[str, bool]:
    """Read streaming body; return (accumulated_text, had_error)."""
    parts: list[str] = []
    err = False
    max_bytes = 2_000_000
    seen = 0

    while True:
        line = resp.readline()
        if not line:
            break
        seen += len(line)
        if seen > max_bytes:
            parts.append("\n\n[truncated: max_bytes]\n")
            break

        raw = line.decode("utf-8", errors="replace").rstrip("\n")
        if not raw.strip():
            continue

        obj = _parse_sse_data_line(raw)
        if obj is not None:
            if isinstance(obj, dict) and obj.get("error"):
                err = True
                parts.append(json.dumps(obj.get("error"), ensure_ascii=False))
                continue
            piece = _extract_text_from_obj(obj)
            if piece:
                parts.append(piece)
            continue

        # Non-SSE: treat whole line as model text (some gateways stream plain text)
        if raw.lstrip().startswith("{"):
            try:
                j = json.loads(raw)
            except json.JSONDecodeError:
                parts.append(raw)
                continue
            if isinstance(j, dict) and j.get("error"):
                err = True
            piece = _extract_text_from_obj(j)
            if piece:
                parts.append(piece)
            continue

        parts.append(raw)

    return ("".join(parts), err)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the NCSA Illinois chat API a question.")
    parser.add_argument(
        "question",
        nargs="*",
        help="Question text (if omitted, uses NCSA_QUESTION env var).",
    )
    parser.add_argument(
        "-q",
        "--question",
        dest="question_override",
        metavar="TEXT",
        default=None,
        help="Question text (alternative to positional args).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream response to stdout (default: wait for full JSON answer).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print request metadata to stderr.",
    )
    args = parser.parse_args()

    api_key = os.getenv("NCSA_CHAT_API_KEY", "").strip()
    if not api_key:
        print(
            "Missing NCSA_CHAT_API_KEY. Export it or add to .env, then re-run.",
            file=sys.stderr,
        )
        return 2

    q_parts = args.question if args.question else None
    if args.question_override is not None:
        question = args.question_override.strip()
    elif q_parts:
        question = " ".join(q_parts).strip()
    else:
        question = os.getenv("NCSA_QUESTION", "").strip()

    if not question:
        parser.error("Provide a question as argv, use -q, or set NCSA_QUESTION.")

    course = os.getenv("NCSA_COURSE_NAME", "IE-421_chetan").strip()
    model = os.getenv("NCSA_MODEL", "Qwen/Qwen2.5-VL-72B-Instruct").strip()
    stream = args.stream

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "Follow instructions carefully. Respond using markdown."
                ),
            },
            {"role": "user", "content": question},
        ],
        "api_key": api_key,
        "course_name": course,
        "stream": stream,
        "temperature": 0.1,
        "retrieval_only": False,
    }

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    if args.verbose:
        print(
            f"POST {URL} model={model!r} course={course!r} stream={stream}",
            file=sys.stderr,
            flush=True,
        )

    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        if args.verbose:
            print(f"HTTP {e.code}", file=sys.stderr, flush=True)
        err_body = e.read().decode("utf-8", errors="replace")
        print(err_body[:8000], file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"Request failed: {e}", file=sys.stderr)
        return 1

    if args.verbose:
        print(f"HTTP {resp.status}", file=sys.stderr, flush=True)

    if not stream:
        data = resp.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            print(data)
            return 0
        if isinstance(obj, dict) and obj.get("error"):
            print(json.dumps(obj.get("error"), ensure_ascii=False), file=sys.stderr)
            return 1
        text = _extract_text_from_obj(obj)
        if text is not None:
            print(text)
        else:
            print(json.dumps(obj, ensure_ascii=False, indent=2))
        return 0

    text, had_err = _stream_collect(resp)
    if had_err:
        print(text, file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
