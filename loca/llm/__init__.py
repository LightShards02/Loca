"""LLM client package — provider factory and public re-exports."""

from loca.llm.anthropic_client import AnthropicClient
from loca.llm.base import (
    ContentBlock,
    LLMClient,
    LLMResponse,
    StreamEnd,
    StreamEvent,
    TextBlock,
    TextDelta,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDelta,
)
from loca.llm.codex_client import CodexClient
from loca.llm.openai_client import OpenAIClient


def get_llm_client(config: "LocaConfig") -> LLMClient:  # noqa: F821
    """Instantiate the correct LLM client for the configured provider.

    For ``openai-codex``, loads a valid OAuth token from ``~/.loca/auth.json``
    (refreshing automatically if needed) and constructs a :class:`CodexClient`.

    Args:
        config: Fully loaded :class:`loca.config.LocaConfig`.

    Returns:
        A concrete :class:`LLMClient` instance.

    Raises:
        RuntimeError: If ``openai-codex`` is selected but no valid OAuth token
            exists (user needs to run ``loca --login``).
        ValueError:   If the provider string is unrecognised.
    """
    provider = config.model.provider

    if provider == "anthropic":
        return AnthropicClient(
            api_key=config.model.api_key,
            model=config.model.name,
            temperature=config.model.temperature,
            top_p=config.model.top_p,
            thinking_budget_tokens=config.model.thinking_budget_tokens,
            base_url=config.model.base_url,
        )

    if provider == "openai":
        return OpenAIClient(
            api_key=config.model.api_key,
            model=config.model.name,
            temperature=config.model.temperature,
            top_p=config.model.top_p,
            reasoning_effort=config.model.reasoning_effort,
            seed=config.model.seed,
            base_url=config.model.base_url,
        )

    if provider == "openai-codex":
        from loca.auth import get_valid_token

        tokens = get_valid_token()
        if not tokens:
            raise RuntimeError(
                "No valid Codex OAuth token. Run `loca --login` to authenticate."
            )
        return CodexClient(
            access_token=tokens["access"],
            account_id=tokens["accountId"],
            model=config.model.name,
            temperature=config.model.temperature,
            top_p=config.model.top_p,
            reasoning_effort=config.model.reasoning_effort,
            seed=config.model.seed,
        )

    raise ValueError(f"Unknown provider: {provider!r}")


__all__ = [
    "get_llm_client",
    "LLMClient",
    "LLMResponse",
    "StreamEvent",
    "StreamEnd",
    "TextBlock",
    "TextDelta",
    "ToolUseBlock",
    "ToolUseDelta",
    "ToolResultBlock",
    "ContentBlock",
    "AnthropicClient",
    "OpenAIClient",
    "CodexClient",
]
