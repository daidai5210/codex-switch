import json
import logging
import time
from typing import AsyncIterator, Callable

import httpx

from convert.utils import uid
from upstream.client import STREAM_READ_ERRORS

log = logging.getLogger("codex-switch")


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _reasoning_start_events(
    reasoning_item_id: str,
    output_index: int,
) -> list[str]:
    return [
        _sse("response.output_item.added", {
            "type": "response.output_item.added",
            "output_index": output_index,
            "item": {
                "id": reasoning_item_id,
                "object": "response.output_item",
                "type": "reasoning",
                "status": "in_progress",
            },
        }),
        _sse("response.reasoning_summary_part.added", {
            "type": "response.reasoning_summary_part.added",
            "item_id": reasoning_item_id,
            "output_index": output_index,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        }),
    ]


def _reasoning_done_events(
    reasoning_item_id: str,
    output_index: int,
    full_reasoning: str,
) -> list[str]:
    summary_part = {"type": "summary_text", "text": full_reasoning}
    reasoning_item = {
        "id": reasoning_item_id,
        "object": "response.output_item",
        "type": "reasoning",
        "status": "completed",
        "summary": [summary_part],
    }
    return [
        _sse("response.reasoning_summary_text.done", {
            "type": "response.reasoning_summary_text.done",
            "item_id": reasoning_item_id,
            "output_index": output_index,
            "summary_index": 0,
            "text": full_reasoning,
        }),
        _sse("response.reasoning_summary_part.done", {
            "type": "response.reasoning_summary_part.done",
            "item_id": reasoning_item_id,
            "output_index": output_index,
            "summary_index": 0,
            "part": summary_part,
        }),
        _sse("response.output_item.done", {
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": reasoning_item,
        }),
    ]


async def stream_chat_to_responses(
    upstream: httpx.Response,
    response_id: str,
    model: str,
    on_complete: Callable[[list[dict]], None] | None = None,
) -> AsyncIterator[str]:
    """Convert Chat Completions SSE stream to Responses API SSE events."""
    message_item_id = uid("msg")
    reasoning_item_id = uid("msg")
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
    full_reasoning = ""
    finish_reason = "stop"
    usage: dict = {}
    tool_calls_buf: dict[int, dict] = {}
    tool_item_ids: dict[int, str] = {}
    tool_item_added: set[int] = set()
    in_tool_call = False
    text_started = False
    reasoning_started = False
    reasoning_finalized = False
    reasoning_output_index = 0
    message_output_index = 0
    tool_base_index = 0
    stream_error: Exception | None = None
    has_partial_output = False

    def _finalize_reasoning() -> list[str]:
        nonlocal reasoning_finalized
        if not reasoning_started or reasoning_finalized:
            return []
        reasoning_finalized = True
        return _reasoning_done_events(reasoning_item_id, reasoning_output_index, full_reasoning)

    try:
        async for line in upstream.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if chunk.get("usage"):
                usage = chunk["usage"]

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason") or finish_reason

            reasoning_token = delta.get("reasoning_content") or ""
            if reasoning_token:
                has_partial_output = True
                if not reasoning_started:
                    reasoning_started = True
                    reasoning_output_index = 0
                    tool_base_index = 1
                    for event in _reasoning_start_events(reasoning_item_id, reasoning_output_index):
                        yield event
                full_reasoning += reasoning_token
                yield _sse("response.reasoning_summary_text.delta", {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": reasoning_item_id,
                    "output_index": reasoning_output_index,
                    "summary_index": 0,
                    "delta": reasoning_token,
                })

            if delta.get("tool_calls"):
                for event in _finalize_reasoning():
                    yield event
                in_tool_call = True
                has_partial_output = True
                if not reasoning_started:
                    tool_base_index = 0
                for tc_delta in delta["tool_calls"]:
                    idx = tc_delta.get("index", 0)
                    out_idx = tool_base_index + idx
                    if idx not in tool_calls_buf:
                        tool_calls_buf[idx] = {"id": "", "name": "", "arguments": ""}
                        tool_item_ids[idx] = uid("msg")
                    buf = tool_calls_buf[idx]
                    prev_args = buf["arguments"]

                    if tc_delta.get("id"):
                        buf["id"] += tc_delta["id"]
                    fn = tc_delta.get("function", {})
                    if fn.get("name"):
                        buf["name"] += fn["name"]
                    if fn.get("arguments"):
                        buf["arguments"] += fn["arguments"]

                    fc_item_id = tool_item_ids[idx]
                    tc_id = buf["id"] or fc_item_id

                    if idx not in tool_item_added and buf["name"]:
                        tool_item_added.add(idx)
                        yield _sse("response.output_item.added", {
                            "type": "response.output_item.added",
                            "output_index": out_idx,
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

                    args_delta = fn.get("arguments", "")
                    if args_delta:
                        yield _sse("response.function_call_arguments.delta", {
                            "type": "response.function_call_arguments.delta",
                            "item_id": fc_item_id,
                            "output_index": out_idx,
                            "delta": args_delta,
                        })
                    elif buf["arguments"] != prev_args and buf["arguments"]:
                        new_part = buf["arguments"][len(prev_args):]
                        if new_part:
                            yield _sse("response.function_call_arguments.delta", {
                                "type": "response.function_call_arguments.delta",
                                "item_id": fc_item_id,
                                "output_index": out_idx,
                                "delta": new_part,
                            })

            token = delta.get("content") or ""
            if token:
                for event in _finalize_reasoning():
                    yield event
                has_partial_output = True
                if not text_started:
                    text_started = True
                    message_output_index = 1 if reasoning_started else 0
                    yield _sse("response.output_item.added", {
                        "type": "response.output_item.added",
                        "output_index": message_output_index,
                        "item": {
                            "id": message_item_id,
                            "object": "response.output_item",
                            "type": "message",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        },
                    })
                    yield _sse("response.content_part.added", {
                        "type": "response.content_part.added",
                        "item_id": message_item_id,
                        "output_index": message_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    })
                full_text += token
                yield _sse("response.output_text.delta", {
                    "type": "response.output_text.delta",
                    "item_id": message_item_id,
                    "output_index": message_output_index,
                    "content_index": 0,
                    "delta": token,
                })
    except STREAM_READ_ERRORS as exc:
        stream_error = exc
        log.warning("upstream stream read error during chat completion: %s", exc)

    usage_block = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }

    final_output: list[dict] = []

    for event in _finalize_reasoning():
        yield event
    if reasoning_started:
        final_output.append({
            "id": reasoning_item_id,
            "object": "response.output_item",
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_reasoning}],
        })

    if in_tool_call and tool_calls_buf:
        for idx in sorted(tool_calls_buf):
            buf = tool_calls_buf[idx]
            out_idx = tool_base_index + idx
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
                    "output_index": out_idx,
                    "item": {**fc_item, "status": "in_progress", "arguments": ""},
                })

            yield _sse("response.function_call_arguments.done", {
                "type": "response.function_call_arguments.done",
                "item_id": fc_item_id,
                "output_index": out_idx,
                "arguments": buf["arguments"],
            })
            yield _sse("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": fc_item,
            })
    elif text_started:
        msg_item = {
            "id": message_item_id,
            "object": "response.output_item",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": full_text, "annotations": []}],
        }
        final_output.append(msg_item)
        yield _sse("response.output_text.done", {
            "type": "response.output_text.done",
            "item_id": message_item_id,
            "output_index": message_output_index,
            "content_index": 0,
            "text": full_text,
        })
        yield _sse("response.content_part.done", {
            "type": "response.content_part.done",
            "item_id": message_item_id,
            "output_index": message_output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": full_text, "annotations": []},
        })
        yield _sse("response.output_item.done", {
            "type": "response.output_item.done",
            "output_index": message_output_index,
            "item": msg_item,
        })

    for event in _emit_stream_terminal(
        response_id, created_at, model, final_output, usage_block, finish_reason,
        stream_error, has_partial_output, on_complete,
    ):
        yield event


def _emit_stream_terminal(
    response_id: str,
    created_at: int,
    model: str,
    final_output: list[dict],
    usage_block: dict,
    finish_reason: str,
    stream_error: Exception | None,
    has_partial_output: bool,
    on_complete: Callable[[list[dict]], None] | None,
):
    if stream_error:
        status = "incomplete" if has_partial_output else "failed"
        yield _sse("response.failed", {
            "type": "response.failed",
            "response": {
                "id": response_id,
                "object": "response",
                "created_at": created_at,
                "model": model,
                "status": status,
                "output": final_output,
                "usage": usage_block,
                "stop_reason": finish_reason,
                "error": {
                    "type": "upstream_error",
                    "code": type(stream_error).__name__,
                    "message": str(stream_error) or "upstream stream interrupted",
                },
            },
        })
        return

    yield _sse("response.completed", {
        "type": "response.completed",
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "status": "completed",
            "output": final_output,
            "usage": usage_block,
            "stop_reason": finish_reason,
        },
    })
    if on_complete:
        on_complete(final_output)
