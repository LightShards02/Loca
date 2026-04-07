"""OpenAI/Codex model capability helpers.

The OpenAI GPT-5 family has model-specific reasoning and sampling rules.
Keep the policy in one place so request-building code stays readable.
"""

from __future__ import annotations

import re
import sys

_SNAPSHOT_SUFFIX_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# Current official GPT-5 reasoning effort support, updated through GPT-5.4.
_KNOWN_REASONING_EFFORTS: dict[str, set[str]] = {
    "gpt-5": {"minimal", "low", "medium", "high"},
    "gpt-5.3-chat-latest": set(),
    "gpt-5-pro": {"high"},
    "gpt-5-mini": {"minimal", "low", "medium", "high"},
    "gpt-5-nano": {"minimal", "low", "medium", "high"},
    "gpt-5.1": {"none", "low", "medium", "high"},
    "gpt-5.2": {"none", "low", "medium", "high", "xhigh"},
    "gpt-5.2-pro": {"medium", "high", "xhigh"},
    "gpt-5.4": {"none", "low", "medium", "high", "xhigh"},
    "gpt-5.4-mini": {"none", "low", "medium", "high", "xhigh"},
    "gpt-5.4-nano": {"none", "low", "medium", "high", "xhigh"},
    "gpt-5.4-pro": {"medium", "high", "xhigh"},
    "gpt-5-codex": {"low", "medium", "high", "xhigh"},
    "gpt-5.1-codex": {"low", "medium", "high"},
    "gpt-5.1-codex-max": {"none", "medium", "high", "xhigh"},
    "gpt-5.1-codex-mini": {"medium", "high"},
    "gpt-5.2-codex": {"low", "medium", "high", "xhigh"},
    "gpt-5.3-codex": {"low", "medium", "high", "xhigh"},
    "codex-mini-latest": {"medium", "high"},
}

# Sampling is only documented as compatible with explicit non-reasoning mode on
# selected GPT-5 API models. For Codex models, keep behavior conservative and
# suppress sampling params unless OpenAI documents support.
_SAMPLING_SUPPORTED_WITH_NONE = {
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
}


def normalize_model_name(model: str) -> str:
    """Normalize a model alias or snapshot name for capability lookups."""
    return _SNAPSHOT_SUFFIX_RE.sub("", model.strip().lower())


def effective_reasoning_effort(model: str, reasoning_effort: str | None) -> str | None:
    """Return the reasoning effort to send to OpenAI, if any.

    ``none`` is special: if the target model does not support it, omitting the
    field is safer than sending an invalid request. Other unsupported values are
    left untouched so the API can surface a precise error to the caller.
    """
    if reasoning_effort is None:
        return None

    normalized = normalize_model_name(model)
    supported = _KNOWN_REASONING_EFFORTS.get(normalized)
    if supported == set():
        return None
    if reasoning_effort == "none" and supported is not None and "none" not in supported:
        return None
    return reasoning_effort


def should_send_sampling_params(model: str, reasoning_effort: str | None) -> bool:
    """Return whether ``temperature``/``top_p`` should be sent.

    For current GPT-5 models, sampling params are only safe in explicit
    non-reasoning mode on a documented subset of models. For unknown models,
    preserve the historical behavior and send sampling params unless reasoning
    is explicitly enabled.
    """
    if reasoning_effort not in (None, "none"):
        return False

    normalized = normalize_model_name(model)
    if normalized.startswith("gpt-5") or "codex" in normalized:
        return reasoning_effort == "none" and normalized in _SAMPLING_SUPPORTED_WITH_NONE
    return True


def emit_sampling_suppression_warning(
    model: str,
    reasoning_effort: str | None,
    temperature: float | None,
    top_p: float | None,
) -> None:
    """Log a stderr warning when configured sampling params are suppressed."""
    if should_send_sampling_params(model, reasoning_effort):
        return

    suppressed: list[str] = []
    if temperature is not None:
        suppressed.append("temperature")
    if top_p is not None:
        suppressed.append("top_p")
    if not suppressed:
        return

    params = ", ".join(suppressed)
    effort = reasoning_effort if reasoning_effort is not None else "default"
    print(
        f"[LOCA] Warning: suppressing unsupported sampling params ({params}) "
        f"for model '{model}' with reasoning_effort={effort}.",
        file=sys.stderr,
        flush=True,
    )
