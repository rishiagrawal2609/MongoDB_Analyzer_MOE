"""Native Qwen tool-calling format helpers.

Qwen2.5 emits tool calls in this exact shape:

    <tool_call>
    {"name": "<function>", "arguments": {...}}
    </tool_call>

Tool *definitions* are inlined in the system prompt as JSON inside
``<tools>...</tools>`` tags. This module centralises both directions
(building a system prompt with tools, and rendering a tool-call message)
so all three models share an identical wire format.

References: https://qwenlm.github.io/blog/qwen2.5/ (function calling section)
and the official Hermes/Qwen2.5 chat template.
"""

from __future__ import annotations

import json
from typing import Any


TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOLS_OPEN = "<tools>"
TOOLS_CLOSE = "</tools>"


def render_tools_block(tools: list[dict[str, Any]]) -> str:
    """Render a list of OpenAI-style tool definitions for inclusion in
    the system prompt, using the native Qwen ``<tools>`` wrapper."""
    body = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return f"{TOOLS_OPEN}\n{body}\n{TOOLS_CLOSE}"


def system_prompt_with_tools(persona: str, tools: list[dict[str, Any]]) -> str:
    """Compose a Qwen-style system prompt that exposes the given tools.

    Parameters
    ----------
    persona:
        Plain-text role description ("You are a MongoDB query expert...").
    tools:
        List of OpenAI-format function-tool definitions.
    """
    return (
        f"{persona}\n\n"
        "You may call one of the following functions. Return your call as a "
        "JSON object inside <tool_call>...</tool_call> tags.\n\n"
        f"{render_tools_block(tools)}"
    )


def render_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Render an assistant-side tool-call message body."""
    payload = {"name": name, "arguments": arguments}
    return f"{TOOL_CALL_OPEN}\n{json.dumps(payload, ensure_ascii=False)}\n{TOOL_CALL_CLOSE}"


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Best-effort parser: extract the first tool-call JSON in ``text``.

    Returns ``None`` if the text contains no tool-call block or the JSON
    is malformed. Used by evaluation scripts.
    """
    start = text.find(TOOL_CALL_OPEN)
    end = text.find(TOOL_CALL_CLOSE, start + 1)
    if start == -1 or end == -1:
        return None
    body = text[start + len(TOOL_CALL_OPEN) : end].strip()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def to_chat_messages(
    persona: str,
    tools: list[dict[str, Any]],
    instruction: str,
    context: str | None,
    tool_name: str,
    tool_arguments: dict[str, Any],
    explanation: str | None = None,
) -> list[dict[str, str]]:
    """Build a 3-turn chat-template message list ready for tokenisation.

    The assistant turn contains the tool call, optionally followed by a
    natural-language explanation. This is the canonical training-time
    serialisation used by all three models.
    """
    user_text = instruction if not context else f"{instruction}\n\nContext:\n{context}"
    assistant_text = render_tool_call(tool_name, tool_arguments)
    if explanation:
        assistant_text = f"{assistant_text}\n\n{explanation}"
    return [
        {"role": "system", "content": system_prompt_with_tools(persona, tools)},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
