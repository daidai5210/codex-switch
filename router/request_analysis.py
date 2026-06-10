"""Analyze client requests for routing (images, estimated token count)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from convert.utils import extract_text
from store.context import conversation_store

# Rough heuristics (no tiktoken dependency)
CHARS_PER_TOKEN = 4
TOKENS_PER_IMAGE = 1024
REQUEST_OVERHEAD_TOKENS = 512
DEFAULT_OUTPUT_RESERVE = 8192
TOKEN_SAFETY_MARGIN = 1.15

IMAGE_CONTENT_TYPES = frozenset({
    "image",
    "image_url",
    "input_image",
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
})


@dataclass(frozen=True)
class RequestProfile:
    has_images: bool
    estimated_tokens: int
    image_count: int
    text_chars: int
    history_chars: int = 0
    output_reserve: int = 0


def _part_is_image(part: dict) -> bool:
    ptype = str(part.get("type", "")).lower()
    if ptype in IMAGE_CONTENT_TYPES or "image" in ptype:
        return True
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") in ("base64", "url", "file"):
        media = str(source.get("media_type", "")).lower()
        if media.startswith("image/"):
            return True
        if ptype == "image":
            return True
    if part.get("image_url") or part.get("url") and ptype in ("input_image", "image"):
        return True
    return False


def _scan_content(content, stats: dict) -> None:
    if content is None:
        return
    if isinstance(content, str):
        stats["text_chars"] += len(content)
        return
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                stats["text_chars"] += len(part)
            elif isinstance(part, dict):
                if _part_is_image(part):
                    stats["image_count"] += 1
                    stats["has_images"] = True
                else:
                    stats["text_chars"] += len(extract_text(part.get("text", part.get("content", ""))))
                    if part.get("text"):
                        pass
                    elif part.get("content"):
                        _scan_content(part.get("content"), stats)
        return
    if isinstance(content, dict):
        if _part_is_image(content):
            stats["image_count"] += 1
            stats["has_images"] = True
        else:
            stats["text_chars"] += len(extract_text(content))


def _scan_message(msg: dict, stats: dict) -> None:
    if not isinstance(msg, dict):
        return
    _scan_content(msg.get("content"), stats)
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                _scan_content(block.get("content"), stats)
    if msg.get("tool_calls"):
        stats["text_chars"] += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if msg.get("tool_call_id"):
        stats["text_chars"] += len(str(msg.get("content", "")))


def _scan_responses_input(input_data, stats: dict) -> None:
    if isinstance(input_data, str):
        stats["text_chars"] += len(input_data)
        return
    if isinstance(input_data, dict):
        input_data = [input_data]
    if not isinstance(input_data, list):
        return
    for item in input_data:
        if isinstance(item, str):
            stats["text_chars"] += len(item)
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type", "")).lower()
        if itype in IMAGE_CONTENT_TYPES or itype == "input_image":
            stats["image_count"] += 1
            stats["has_images"] = True
        if item.get("image_url"):
            stats["image_count"] += 1
            stats["has_images"] = True
        _scan_content(item.get("content"), stats)
        if item.get("output"):
            stats["text_chars"] += len(str(item.get("output")))
        for tc in item.get("tool_calls") or []:
            fn = tc.get("function", {})
            stats["text_chars"] += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))


def _output_reserve(body: dict) -> int:
    for key in ("max_output_tokens", "max_tokens", "max_completion_tokens"):
        val = body.get(key)
        if val is not None:
            try:
                return max(int(val), 1024)
            except (TypeError, ValueError):
                pass
    return DEFAULT_OUTPUT_RESERVE


def analyze_request(client_protocol: str, body: dict) -> RequestProfile:
    stats = {"has_images": False, "image_count": 0, "text_chars": 0}
    history_chars = 0

    instructions = body.get("instructions") or body.get("system")
    if instructions:
        stats["text_chars"] += len(str(instructions))

    if client_protocol == "responses":
        history = conversation_store.resolve_base_messages(body)
        hist_stats = {"has_images": False, "image_count": 0, "text_chars": 0}
        for msg in history:
            _scan_message(msg, hist_stats)
        history_chars = hist_stats["text_chars"]
        stats["text_chars"] += history_chars
        stats["has_images"] = stats["has_images"] or hist_stats["has_images"]
        stats["image_count"] += hist_stats["image_count"]
        _scan_responses_input(body.get("input", body.get("messages", [])), stats)
    elif client_protocol == "chat":
        for msg in body.get("messages") or []:
            _scan_message(msg, stats)
    elif client_protocol == "anthropic":
        for msg in body.get("messages") or []:
            _scan_message(msg, stats)

    tools = body.get("tools")
    if tools:
        try:
            stats["text_chars"] += len(json.dumps(tools, ensure_ascii=False))
        except (TypeError, ValueError):
            stats["text_chars"] += len(str(tools))

    output_reserve = _output_reserve(body)
    text_tokens = stats["text_chars"] // CHARS_PER_TOKEN
    image_tokens = stats["image_count"] * TOKENS_PER_IMAGE
    base = text_tokens + image_tokens + REQUEST_OVERHEAD_TOKENS + output_reserve
    estimated = int(base * TOKEN_SAFETY_MARGIN)

    return RequestProfile(
        has_images=stats["has_images"],
        estimated_tokens=max(estimated, REQUEST_OVERHEAD_TOKENS),
        image_count=stats["image_count"],
        text_chars=stats["text_chars"],
        history_chars=history_chars,
        output_reserve=output_reserve,
    )


def is_context_overflow_error(status_code: int, err_body: bytes | str) -> bool:
    if status_code not in (400, 413):
        return False
    text = err_body.decode(errors="replace") if isinstance(err_body, bytes) else err_body
    lower = text.lower()
    hints = (
        "context",
        "token",
        "too long",
        "maximum",
        "input length",
        "invalidparameter",
        "context_length",
        "max_tokens",
    )
    return any(h in lower for h in hints)
