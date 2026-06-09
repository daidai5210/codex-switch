import json
import logging

import config
from convert.messages import build_messages
from convert.request import responses_tools_to_chat
from convert.utils import extract_text

log = logging.getLogger("codex-switch")


def _chat_tools_to_anthropic(tools: list[dict]) -> list[dict]:
    result = []
    for t in tools:
        if t.get("type") != "function":
            continue
        fn = t.get("function", {})
        result.append({
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return result


def chat_messages_to_anthropic(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Convert OpenAI-style messages to Anthropic Messages format."""
    system_parts: list[str] = []
    anthropic_messages: list[dict] = []

    for msg in messages:
        role = msg.get("role", "")
        if role == "system":
            system_parts.append(extract_text(msg.get("content", "")))
            continue

        if role == "user":
            anthropic_messages.append({"role": "user", "content": extract_text(msg.get("content", ""))})
            continue

        if role == "assistant":
            if msg.get("tool_calls"):
                blocks: list[dict] = []
                if content := msg.get("content"):
                    blocks.append({"type": "text", "text": extract_text(content)})
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    try:
                        tool_input = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        tool_input = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": tool_input,
                    })
                anthropic_messages.append({"role": "assistant", "content": blocks})
            else:
                anthropic_messages.append({
                    "role": "assistant",
                    "content": extract_text(msg.get("content", "")),
                })
            continue

        if role == "tool":
            anthropic_messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id", ""),
                    "content": str(msg.get("content", "")),
                }],
            })

    system = "\n".join(system_parts) if system_parts else None
    return system, anthropic_messages


def build_anthropic_payload(body: dict, *, base_url: str | None = None) -> dict:
    """Convert a Responses API request body to Anthropic Messages format."""
    url = base_url or config.ANTHROPIC_BASE_URL
    model, messages = build_messages(body, base_url=url, protocol="anthropic")
    system, anthropic_messages = chat_messages_to_anthropic(messages)

    payload: dict = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": body.get("max_output_tokens", body.get("max_tokens", 4096)),
        "stream": body.get("stream", False),
    }

    if system:
        payload["system"] = system
    if "temperature" in body:
        payload["temperature"] = body["temperature"]
    if "top_p" in body:
        payload["top_p"] = body["top_p"]
    if "stop" in body:
        payload["stop_sequences"] = body["stop"] if isinstance(body["stop"], list) else [body["stop"]]

    chat_tools = responses_tools_to_chat(body.get("tools"))
    if chat_tools:
        payload["tools"] = _chat_tools_to_anthropic(chat_tools)

    return payload
