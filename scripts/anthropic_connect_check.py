#!/usr/bin/env python3
"""Smoke-test an Anthropic Messages API endpoint (or compatible proxy).

Edit the constants below, then run::

    python scripts/anthropic_connect_check.py

Uses the official ``anthropic`` SDK with optional ``base_url`` (default is
Anthropic's API host). Proxies must speak the same Messages API.
"""

from __future__ import annotations

import sys

# --- edit these ---
BASE_URL = "https://api.kimi.com/coding/"
MODEL = "kimi-for-coding"
API_KEY = "KEY"
TIMEOUT_S = 60.0
# --- end edit ---


def main() -> int:
    base_url = BASE_URL.strip().rstrip("/")
    model = MODEL.strip()
    api_key = API_KEY.strip()
    if not base_url:
        print("error: set BASE_URL", file=sys.stderr)
        return 2
    if not model:
        print("error: set MODEL", file=sys.stderr)
        return 2
    if not api_key:
        print("error: set API_KEY", file=sys.stderr)
        return 2

    try:
        import anthropic
    except ImportError:
        print("error: install the anthropic package (e.g. pip install anthropic)", file=sys.stderr)
        return 1

    client = anthropic.Anthropic(
        api_key=api_key,
        base_url=base_url,
        timeout=TIMEOUT_S,
    )

    try:
        msg = client.messages.create(
            model=model,
            max_tokens=16,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        )
    except Exception as e:
        print(f"request failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    text_parts: list[str] = []
    for block in msg.content:
        if block.type == "text":
            text_parts.append(block.text)
    text = " ".join(text_parts).strip()
    print("status: ok")
    print(f"model: {model}")
    print(f"reply: {text!r}")
    if msg.usage is not None:
        u = msg.usage
        print(
            "usage: "
            f"input_tokens={u.input_tokens} output_tokens={u.output_tokens}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
