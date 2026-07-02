"""Low-level Anthropic async client wrapper.

Provides a single `call_with_tool` helper that forces a specific tool call
and returns its validated input dict. The SDK's built-in retry handles
rate-limit (429) and transient server (5xx) errors automatically.
"""

import anthropic

from app.core.config import settings

_client: anthropic.AsyncAnthropic | None = None


def get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key,
            max_retries=settings.llm_max_retries,
            timeout=settings.llm_timeout,
        )
    return _client


async def call_for_text(
    *,
    system: str,
    messages: list[dict],
    max_tokens: int = 200,
    model: str | None = None,
) -> str:
    """Make a Claude API call and return the plain text response."""
    client = get_client()
    response = await client.messages.create(
        model=model or settings.llm_model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    for block in response.content:
        if hasattr(block, "text"):
            return block.text.strip()
    return ""


async def call_with_tool(
    *,
    system: str,
    messages: list[dict],
    tool: dict,
    model: str | None = None,
    max_tokens: int = 4096,
) -> dict:
    """Make a Claude API call that is forced to invoke `tool`.

    Returns the tool's `input` dict on success.
    Raises `anthropic.APIError` subclasses on unrecoverable failure.
    """
    client = get_client()
    response = await client.messages.create(
        model=model or settings.llm_model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
    )
    for block in response.content:
        if block.type == "tool_use" and block.name == tool["name"]:
            return block.input
    # Should never reach here when tool_choice forces the call, but guard anyway.
    raise RuntimeError(
        f"Claude did not invoke tool '{tool['name']}'. "
        f"Stop reason: {response.stop_reason}. Content: {response.content}"
    )
