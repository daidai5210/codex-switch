import json
import time

import config
from convert.utils import uid


def anthropic_response_to_responses(anthropic_resp: dict, response_id: str) -> dict:
    """Convert a non-streaming Anthropic Messages response to Responses API format."""
    content_blocks = anthropic_resp.get("content", [])
    output: list[dict] = []
    text_parts: list[str] = []

    for block in content_blocks:
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            output.append({
                "id": uid("msg"),
                "object": "response.output_item",
                "type": "function_call",
                "call_id": block.get("id", uid("call")),
                "name": block.get("name", ""),
                "arguments": json.dumps(block.get("input", {})),
                "status": "completed",
            })

    if text_parts and not any(b.get("type") == "tool_use" for b in content_blocks):
        output.append({
            "id": uid("msg"),
            "object": "response.output_item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "".join(text_parts), "annotations": []}],
        })

    usage = anthropic_resp.get("usage", {})
    stop = anthropic_resp.get("stop_reason", "end_turn")

    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "model": anthropic_resp.get("model", config.DEFAULT_MODEL),
        "status": "completed",
        "output": output,
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
        "stop_reason": stop,
    }


def assistant_message_from_anthropic(anthropic_resp: dict) -> dict | None:
    """Extract assistant message from Anthropic response for conversation store."""
    content_blocks = anthropic_resp.get("content", [])
    tool_calls = []
    text_parts: list[str] = []

    for block in content_blocks:
        if block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append({
                "id": block.get("id", uid("call")),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {})),
                },
            })

    if tool_calls:
        return {"role": "assistant", "content": None, "tool_calls": tool_calls}
    if text_parts:
        return {"role": "assistant", "content": "".join(text_parts)}
    return None
