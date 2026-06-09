"""Shared message building from Responses API requests."""

import config
from convert.utils import extract_text, uid
from providers import get_provider_profile
from store import context as store_context


def responses_input_to_messages(input_data) -> list[dict]:
    """Convert Responses API input to Chat Completions messages."""
    messages: list[dict] = []
    if isinstance(input_data, str):
        return [{"role": "user", "content": input_data}]
    if isinstance(input_data, dict):
        input_data = [input_data]
    if not isinstance(input_data, list):
        return messages

    pending_tool_calls: list[dict] = []

    def flush_tool_calls():
        if pending_tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_tool_calls)})
            pending_tool_calls.clear()

    for item in input_data:
        if isinstance(item, str):
            flush_tool_calls()
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue

        itype = item.get("type", "")
        role = item.get("role", "")

        if itype == "function_call_output":
            flush_tool_calls()
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", uid("call")),
                "content": str(item.get("output", "")),
            })
        elif itype == "function_call":
            pending_tool_calls.append({
                "id": item.get("call_id", uid("call")),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            })
        elif role == "system":
            flush_tool_calls()
            messages.append({"role": "system", "content": extract_text(item.get("content", ""))})
        elif role in ("assistant", "model"):
            flush_tool_calls()
            messages.append({"role": "assistant", "content": extract_text(item.get("content", ""))})
        else:
            flush_tool_calls()
            messages.append({
                "role": "user",
                "content": extract_text(item.get("content", item.get("text", ""))),
            })

    flush_tool_calls()
    return messages


def build_messages(
    body: dict,
    *,
    base_url: str | None = None,
    protocol: str | None = None,
    default_model: str | None = None,
    reasoning_model: str | None = None,
) -> tuple[str, list[dict]]:
    """Build model name and chat-style messages from a Responses API body."""
    upstream_protocol = protocol or config.UPSTREAM_PROTOCOL
    if base_url is None:
        base_url = config.ANTHROPIC_BASE_URL if upstream_protocol == "anthropic" else config.BASE_URL
    profile = get_provider_profile(base_url)
    model = profile.resolve_model(
        body,
        default_model or config.DEFAULT_MODEL,
        reasoning_model or config.REASONING_MODEL,
    )

    messages: list[dict] = []
    history = store_context.conversation_store.resolve_base_messages(body)
    messages.extend(history)

    if instructions := (body.get("instructions") or body.get("system")):
        if not history or not any(m.get("role") == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": instructions})

    raw_input = body.get("input", body.get("messages", []))
    messages.extend(responses_input_to_messages(raw_input))

    return model, messages
