import time

from config import DEFAULT_MODEL
from convert.utils import uid


def chat_tool_calls_to_responses(tool_calls: list) -> list[dict]:
    items = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        items.append({
            "id": uid("msg"),
            "object": "response.output_item",
            "type": "function_call",
            "call_id": tc.get("id", uid("call")),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
            "status": "completed",
        })
    return items


def assistant_message_from_chat(chat_resp: dict) -> dict | None:
    """Extract assistant message from Chat Completions response for conversation store."""
    choice = chat_resp.get("choices", [{}])[0]
    message = choice.get("message", {})
    if not message:
        return None
    if message.get("tool_calls"):
        return {"role": "assistant", "content": None, "tool_calls": message["tool_calls"]}
    content = message.get("content")
    if content:
        return {"role": "assistant", "content": content}
    return None


def assistant_message_from_output(output: list[dict]) -> dict | None:
    """Build assistant message from Responses API output items."""
    tool_calls = []
    text_parts: list[str] = []
    for item in output:
        if item.get("type") == "function_call":
            tool_calls.append({
                "id": item.get("call_id", uid("call")),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            })
        elif item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    text_parts.append(part.get("text", ""))
    if tool_calls:
        return {"role": "assistant", "content": None, "tool_calls": tool_calls}
    if text_parts:
        return {"role": "assistant", "content": "".join(text_parts)}
    return None


def chat_response_to_responses(chat_resp: dict, response_id: str) -> dict:
    """Convert a non-streaming Chat Completions response to Responses API format."""
    choice = chat_resp.get("choices", [{}])[0]
    message = choice.get("message", {})
    text = message.get("content") or ""
    finish = choice.get("finish_reason", "stop")
    usage = chat_resp.get("usage", {})

    output = []
    if message.get("tool_calls"):
        output.extend(chat_tool_calls_to_responses(message["tool_calls"]))
    elif text:
        output.append({
            "id": uid("msg"),
            "object": "response.output_item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })

    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "model": chat_resp.get("model", DEFAULT_MODEL),
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        "stop_reason": finish,
    }
