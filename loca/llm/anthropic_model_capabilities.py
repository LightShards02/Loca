"""Anthropic Claude model capability helpers."""

from __future__ import annotations

import re
import sys

_SNAPSHOT_SUFFIX_RE = re.compile(r"-\d{8}$")
_CLAUDE_4_FAMILY_RE = re.compile(r"^claude-(opus|sonnet|haiku)-4(?:-|$)")


def normalize_model_name(model: str) -> str:
    """Normalize Claude aliases and dated snapshots for capability checks."""
    return _SNAPSHOT_SUFFIX_RE.sub("", model.strip().lower())


def is_claude_4_family(model: str) -> bool:
    """Return True for Claude 4.x family models."""
    return bool(_CLAUDE_4_FAMILY_RE.match(normalize_model_name(model)))


def select_sampling_params(
    model: str,
    temperature: float | None,
    top_p: float | None,
) -> tuple[float | None, float | None]:
    """Return the sampling params that should be sent for the given model.

    Claude 4+ models accept only one of ``temperature`` or ``top_p``. LOCA keeps
    ``temperature`` when both are configured, because it is the more common
    default control, and suppresses ``top_p`` with a warning.
    """
    if is_claude_4_family(model) and temperature is not None and top_p is not None:
        print(
            f"[LOCA] Warning: Claude 4+ models accept only one of temperature or "
            f"top_p; suppressing top_p for model '{model}'.",
            file=sys.stderr,
            flush=True,
        )
        return temperature, None
    return temperature, top_p
