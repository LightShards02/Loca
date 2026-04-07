#!/usr/bin/env python3
"""Smoke-test an OpenAI-compatible chat-completions endpoint.

Edit the constants below, then run::

    python scripts/openai_protocol_connection_check.py

Uses the official ``openai`` SDK with a custom ``base_url`` (same protocol as
OpenAI's ``/v1/chat/completions``).
"""

from __future__ import annotations

import sys

# --- edit these ---
BASE_URL = "https://api.moonshot.cn/v1"
MODEL = "kimi-k2.5"
API_KEY = "KEY"  # many local servers accept any non-empty string
TIMEOUT_S = 60.0
# --- end edit ---


def main() -> int:
    base_url = BASE_URL.strip().rstrip("/")
    model = MODEL.strip()
    if not base_url:
        print("error: set BASE_URL", file=sys.stderr)
        return 2
    if not model:
        print("error: set MODEL", file=sys.stderr)
        return 2

    api_key = API_KEY.strip() or "not-needed"

    try:
        import openai
    except ImportError:
        print("error: install the openai package (e.g. pip install openai)", file=sys.stderr)
        return 1

    client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=TIMEOUT_S,
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=16,
        )
    except Exception as e:
        print(f"request failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    choice = resp.choices[0] if resp.choices else None
    text = (choice.message.content or "").strip() if choice and choice.message else ""
    print("status: ok")
    print(f"model: {model}")
    print(f"reply: {text!r}")
    if resp.usage is not None:
        u = resp.usage
        print(
            "usage: "
            f"prompt_tokens={u.prompt_tokens} completion_tokens={u.completion_tokens} "
            f"total_tokens={u.total_tokens}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
