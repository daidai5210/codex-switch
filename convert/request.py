import logging

import config
from convert.messages import build_messages
from providers import get_provider_profile

log = logging.getLogger("codex-switch")


def responses_tools_to_chat(tools) -> list[dict]:
    """Convert Responses API tools to Chat Completions tools format."""
    if not tools:
        return []
    result = []
    for t in tools:
        if t.get("type") == "function":
            result.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {}),
                },
            })
    return result


def build_chat_payload(body: dict, *, base_url: str | None = None) -> dict:
    """Convert a Responses API request body to Chat Completions format."""
    url = base_url or config.BASE_URL
    model, messages = build_messages(body, base_url=url, protocol="openai")
    profile = get_provider_profile(url)

    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": body.get("stream", False),
    }

    for key in ("temperature", "top_p", "max_tokens", "stop", "frequency_penalty", "presence_penalty"):
        if key in body:
            payload[key] = body[key]
    if "max_output_tokens" in body and "max_tokens" not in payload:
        payload["max_tokens"] = body["max_output_tokens"]

    chat_tools = responses_tools_to_chat(body.get("tools"))
    if chat_tools:
        payload["tools"] = chat_tools
    if tc := body.get("tool_choice"):
        payload["tool_choice"] = tc

    return profile.adapt_payload(payload, body)
