import json
import logging
import time
from typing import AsyncIterator, Callable

import httpx

from convert.streaming import _emit_stream_terminal
from convert.utils import uid
from upstream.client import STREAM_READ_ERRORS

log = logging.getLogger("codex-switch")


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_anthropic_to_responses(
    upstream: httpx.Response,
    response_id: str,
    model: str,
    on_complete: Callable[[list[dict]], None] | None = None,
) -> AsyncIterator[str]:
    """Convert Anthropic Messages SSE stream to Responses API SSE events."""
    item_id = uid("msg")
    created_at = int(time.time())

    yield _sse("response.created", {
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "status": "in_progress",
            "output": [],
        },
    })

    full_text = ""
    finish_reason = "end_turn"
    usage: dict = {}
    tool_blocks: dict[int, dict] = {}
    tool_item_ids: dict[int, str] = {}
    tool_item_added: set[int] = set()
    text_started = False
    in_tool_call = False
    current_event = ""
    stream_error: Exception | None = None
    has_partial_output = False

    try:
        async for line in upstream.aiter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue

            raw = line[5:].strip()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if current_event == "message_start":
                msg = data.get("message", {})
                if msg.get("usage"):
                    usage = msg["usage"]

            elif current_event == "content_block_start":
                block = data.get("content_block", {})
                idx = data.get("index", 0)
                if block.get("type") == "tool_use":
                    in_tool_call = True
                    has_partial_output = True
                    tool_item_ids[idx] = uid("msg")
                    tool_blocks[idx] = {
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "arguments": "",
                    }
                elif block.get("type") == "text":
                    if not text_started:
                        text_started = True
                        has_partial_output = True
                        yield _sse("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": {
                                "id": item_id,
                                "object": "response.output_item",
                                "type": "message",
                                "role": "assistant",
                                "status": "in_progress",
                                "content": [],
                            },
                        })
                        yield _sse("response.content_part.added", {
                            "type": "response.content_part.added",
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        })

            elif current_event == "content_block_delta":
                idx = data.get("index", 0)
                delta = data.get("delta", {})

                if delta.get("type") == "text_delta":
                    token = delta.get("text", "")
                    if token:
                        has_partial_output = True
                        if not text_started:
                            text_started = True
                            yield _sse("response.output_item.added", {
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "id": item_id,
                                    "object": "response.output_item",
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "in_progress",
                                    "content": [],
                                },
                            })
                            yield _sse("response.content_part.added", {
                                "type": "response.content_part.added",
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            })
                        full_text += token
                        yield _sse("response.output_text.delta", {
                            "type": "response.output_text.delta",
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": token,
                        })

                elif delta.get("type") == "input_json_delta":
                    in_tool_call = True
                    has_partial_output = True
                    partial = delta.get("partial_json", "")
                    if idx not in tool_blocks:
                        tool_blocks[idx] = {"id": "", "name": "", "arguments": ""}
                        tool_item_ids[idx] = uid("msg")
                    buf = tool_blocks[idx]
                    prev_args = buf["arguments"]
                    buf["arguments"] += partial

                    fc_item_id = tool_item_ids[idx]
                    tc_id = buf["id"] or fc_item_id

                    if idx not in tool_item_added and buf["name"]:
                        tool_item_added.add(idx)
                        yield _sse("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": {
                                "id": fc_item_id,
                                "object": "response.output_item",
                                "type": "function_call",
                                "call_id": tc_id,
                                "name": buf["name"],
                                "arguments": "",
                                "status": "in_progress",
                            },
                        })

                    if partial:
                        yield _sse("response.function_call_arguments.delta", {
                            "type": "response.function_call_arguments.delta",
                            "item_id": fc_item_id,
                            "output_index": idx,
                            "delta": partial,
                        })
                    elif buf["arguments"] != prev_args:
                        new_part = buf["arguments"][len(prev_args):]
                        if new_part:
                            yield _sse("response.function_call_arguments.delta", {
                                "type": "response.function_call_arguments.delta",
                                "item_id": fc_item_id,
                                "output_index": idx,
                                "delta": new_part,
                            })

            elif current_event == "content_block_stop":
                block_idx = data.get("index", 0)
                if block_idx in tool_blocks and block_idx not in tool_item_added:
                    buf = tool_blocks[block_idx]
                    if buf.get("name"):
                        tool_item_added.add(block_idx)
                        fc_item_id = tool_item_ids[block_idx]
                        yield _sse("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": block_idx,
                            "item": {
                                "id": fc_item_id,
                                "object": "response.output_item",
                                "type": "function_call",
                                "call_id": buf["id"] or fc_item_id,
                                "name": buf["name"],
                                "arguments": "",
                                "status": "in_progress",
                            },
                        })

            elif current_event == "message_delta":
                delta = data.get("delta", {})
                finish_reason = delta.get("stop_reason", finish_reason)
                if data.get("usage"):
                    usage = data["usage"]
    except STREAM_READ_ERRORS as exc:
        stream_error = exc
        log.warning("upstream stream read error during anthropic messages: %s", exc)

    usage_block = {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
    }

    final_output: list[dict] = []

    if in_tool_call and tool_blocks:
        for idx in sorted(tool_blocks):
            buf = tool_blocks[idx]
            tc_id = buf["id"] or uid("call")
            fc_item_id = tool_item_ids.get(idx, uid("msg"))
            fc_item = {
                "id": fc_item_id,
                "object": "response.output_item",
                "type": "function_call",
                "call_id": tc_id,
                "name": buf["name"],
                "arguments": buf["arguments"],
                "status": "completed",
            }
            final_output.append(fc_item)

            if idx not in tool_item_added:
                yield _sse("response.output_item.added", {
                    "type": "response.output_item.added",
                    "output_index": idx,
                    "item": {**fc_item, "status": "in_progress", "arguments": ""},
                })

            yield _sse("response.function_call_arguments.done", {
                "type": "response.function_call_arguments.done",
                "item_id": fc_item_id,
                "output_index": idx,
                "arguments": buf["arguments"],
            })
            yield _sse("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": idx,
                "item": fc_item,
            })
    elif text_started:
        msg_item = {
            "id": item_id,
            "object": "response.output_item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": full_text, "annotations": []}],
        }
        final_output.append(msg_item)
        yield _sse("response.output_text.done", {
            "type": "response.output_text.done",
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "text": full_text,
        })
        yield _sse("response.output_item.done", {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": msg_item,
        })

    for event in _emit_stream_terminal(
        response_id, created_at, model, final_output, usage_block, finish_reason,
        stream_error, has_partial_output, on_complete,
    ):
        yield event
