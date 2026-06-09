"""Bidirectional conversion between OpenAI Chat Completions and Anthropic Messages."""

from __future__ import annotations

import json
import logging
import time
from typing import AsyncIterator, Callable

import httpx

from convert.anthropic_request import _chat_tools_to_anthropic, chat_messages_to_anthropic
from convert.request import responses_tools_to_chat
from convert.utils import uid
from upstream.client import STREAM_READ_ERRORS

log = logging.getLogger("codex-switch")


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def anthropic_tools_to_chat(tools: list[dict]) -> list[dict]:
    result = []
    for t in tools:
        result.append({
            "type": "function",
            "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return result


def anthropic_messages_to_chat(system: str | None, messages: list[dict]) -> list[dict]:
    """Convert Anthropic Messages to OpenAI Chat messages."""
    result: list[dict] = []
    if system:
        result.append({"role": "system", "content": system})

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "user":
            if isinstance(content, str):
                result.append({"role": "user", "content": content})
            elif isinstance(content, list):
                for block in content:
                    btype = block.get("type")
                    if btype == "tool_result":
                        result.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": str(block.get("content", "")),
                        })
                    elif btype == "text":
                        result.append({"role": "user", "content": block.get("text", "")})
            continue

        if role == "assistant":
            if isinstance(content, str):
                result.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                text_parts: list[str] = []
                tool_calls: list[dict] = []
                for block in content:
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
                    result.append({
                        "role": "assistant",
                        "content": "".join(text_parts) or None,
                        "tool_calls": tool_calls,
                    })
                else:
                    result.append({"role": "assistant", "content": "".join(text_parts)})
    return result


def chat_request_to_anthropic(body: dict) -> dict:
    """OpenAI Chat Completions request → Anthropic Messages request."""
    messages = body.get("messages", [])
    system, anthropic_messages = chat_messages_to_anthropic(messages)

    payload: dict = {
        "model": body["model"],
        "messages": anthropic_messages,
        "max_tokens": body.get("max_tokens", 4096),
        "stream": body.get("stream", False),
    }
    if system:
        payload["system"] = system
    for key in ("temperature", "top_p"):
        if key in body:
            payload[key] = body[key]
    if stop := body.get("stop"):
        payload["stop_sequences"] = stop if isinstance(stop, list) else [stop]
    if tools := body.get("tools"):
        payload["tools"] = _chat_tools_to_anthropic(tools)
    return payload


def anthropic_request_to_chat(body: dict) -> dict:
    """Anthropic Messages request → OpenAI Chat Completions request."""
    system = body.get("system")
    if isinstance(system, list):
        system = "\n".join(
            b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text"
        )
    messages = anthropic_messages_to_chat(system if isinstance(system, str) else None, body.get("messages", []))

    payload: dict = {
        "model": body["model"],
        "messages": messages,
        "stream": body.get("stream", False),
    }
    if "max_tokens" in body:
        payload["max_tokens"] = body["max_tokens"]
    for key in ("temperature", "top_p"):
        if key in body:
            payload[key] = body[key]
    if stops := body.get("stop_sequences"):
        payload["stop"] = stops
    if tools := body.get("tools"):
        payload["tools"] = anthropic_tools_to_chat(tools)
    if tc := body.get("tool_choice"):
        payload["tool_choice"] = tc
    return payload


def chat_response_to_anthropic(chat_resp: dict) -> dict:
    """OpenAI Chat Completions response → Anthropic Messages response."""
    choice = chat_resp.get("choices", [{}])[0]
    message = choice.get("message", {})
    content_blocks: list[dict] = []

    if text := message.get("content"):
        content_blocks.append({"type": "text", "text": text})
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            tool_input = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            tool_input = {}
        content_blocks.append({
            "type": "tool_use",
            "id": tc.get("id", uid("toolu")),
            "name": fn.get("name", ""),
            "input": tool_input,
        })

    usage = chat_resp.get("usage", {})
    stop = choice.get("finish_reason", "stop")
    if stop == "tool_calls":
        stop = "tool_use"

    return {
        "id": chat_resp.get("id", uid("msg")),
        "type": "message",
        "role": "assistant",
        "model": chat_resp.get("model", ""),
        "content": content_blocks,
        "stop_reason": stop,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def anthropic_response_to_chat(anthropic_resp: dict) -> dict:
    """Anthropic Messages response → OpenAI Chat Completions response."""
    content_blocks = anthropic_resp.get("content", [])
    text_parts: list[str] = []
    tool_calls: list[dict] = []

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

    message: dict = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls

    usage = anthropic_resp.get("usage", {})
    stop = anthropic_resp.get("stop_reason", "end_turn")
    finish = "tool_calls" if stop == "tool_use" else "stop"

    return {
        "id": anthropic_resp.get("id", uid("chatcmpl")),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": anthropic_resp.get("model", ""),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


async def stream_chat_to_anthropic(
    upstream: httpx.Response,
    model: str,
) -> AsyncIterator[str]:
    """Convert Chat Completions SSE stream to Anthropic Messages SSE."""
    message_id = uid("msg")
    current_event = "message_start"
    text_started = False
    tool_index = -1
    tool_blocks: dict[int, dict] = {}

    yield _sse("message_start", {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
        },
    })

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

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta", {})

            if content := delta.get("content"):
                if not text_started:
                    text_started = True
                    yield _sse("content_block_start", {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    })
                yield _sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": content},
                })

            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                if idx not in tool_blocks:
                    tool_index += 1
                    tool_blocks[idx] = {"id": "", "name": "", "arguments": ""}
                    yield _sse("content_block_start", {
                        "type": "content_block_start",
                        "index": tool_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": uid("toolu"),
                            "name": "",
                            "input": {},
                        },
                    })
                buf = tool_blocks[idx]
                if tc_id := tc.get("id"):
                    buf["id"] = tc_id
                fn = tc.get("function") or {}
                if fn.get("name"):
                    buf["name"] = fn["name"]
                if args := fn.get("arguments"):
                    buf["arguments"] += args
                    yield _sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": tool_index,
                        "delta": {"type": "input_json_delta", "partial_json": args},
                    })

            if choice.get("finish_reason"):
                if text_started:
                    yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
                for i in range(len(tool_blocks)):
                    yield _sse("content_block_stop", {"type": "content_block_stop", "index": i + (1 if text_started else 0)})
                usage = chunk.get("usage") or {}
                yield _sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {
                        "output_tokens": usage.get("completion_tokens", 0),
                    },
                })
                yield _sse("message_stop", {"type": "message_stop"})
                return
    except STREAM_READ_ERRORS as exc:
        log.warning("chat→anthropic stream error: %s", exc)
        yield _sse("error", {"type": "error", "error": {"type": "upstream_error", "message": str(exc)}})


async def stream_anthropic_to_chat(
    upstream: httpx.Response,
    model: str,
) -> AsyncIterator[str]:
    """Convert Anthropic Messages SSE stream to Chat Completions SSE."""
    completion_id = uid("chatcmpl")
    created = int(time.time())
    current_event = ""
    text_started = False
    tool_index = -1

    def chat_chunk(delta: dict, finish: str | None = None) -> str:
        choice: dict = {"index": 0, "delta": delta}
        if finish:
            choice["finish_reason"] = finish
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [choice],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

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
            if raw == "[DONE]":
                break
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            etype = data.get("type", current_event)

            if etype == "content_block_delta":
                delta = data.get("delta", {})
                if delta.get("type") == "text_delta":
                    if not text_started:
                        text_started = True
                        yield chat_chunk({"role": "assistant", "content": ""})
                    yield chat_chunk({"content": delta.get("text", "")})
                elif delta.get("type") == "input_json_delta":
                    tool_index = data.get("index", tool_index)
                    yield chat_chunk({
                        "tool_calls": [{
                            "index": max(tool_index, 0),
                            "function": {"arguments": delta.get("partial_json", "")},
                        }],
                    })

            elif etype == "content_block_start":
                block = data.get("content_block", {})
                if block.get("type") == "tool_use":
                    tool_index = data.get("index", tool_index)
                    yield chat_chunk({
                        "tool_calls": [{
                            "index": max(tool_index, 0),
                            "id": block.get("id", uid("call")),
                            "type": "function",
                            "function": {"name": block.get("name", ""), "arguments": ""},
                        }],
                    })

            elif etype in ("message_delta", "message_stop"):
                stop = data.get("delta", {}).get("stop_reason", "stop")
                finish = "tool_calls" if stop == "tool_use" else "stop"
                yield chat_chunk({}, finish=finish)
                yield "data: [DONE]\n\n"
                return
    except STREAM_READ_ERRORS as exc:
        log.warning("anthropic→chat stream error: %s", exc)
        yield f"data: {json.dumps({'error': str(exc)})}\n\n"
