#!/usr/bin/env python3
"""Smoke test: health endpoint and request conversion without a real upstream API."""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from convert.anthropic_request import build_anthropic_payload, chat_messages_to_anthropic
from convert.anthropic_response import anthropic_response_to_responses
from convert.request import build_chat_payload
from convert.response import chat_response_to_responses
from providers import detect_provider
from store.context import ConversationStore


def test_health_fields():
    import asyncio
    from main import health
    from router.backend import reset_registry

    with patch.object(config, "UPSTREAM_PROTOCOL", "openai"), \
         patch.object(config, "BASE_URL", "https://api.deepseek.com/v1"), \
         patch.object(config, "API_KEY", "test-key"):
        reset_registry()
        result = asyncio.run(health())
        assert result["status"] == "ok"
        assert result["upstream_protocol"] == "openai"
        assert result["provider"] == "deepseek"
        assert result["backends"]
    print("  [ok] health endpoint fields")


def test_openai_conversion():
    payload = build_chat_payload({"model": "gpt-4o", "input": "hello", "instructions": "be helpful"})
    assert payload["model"] != "gpt-4o"
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][-1]["content"] == "hello"
    print("  [ok] OpenAI request conversion")


def test_anthropic_conversion():
    with patch.object(config, "UPSTREAM_PROTOCOL", "anthropic"), \
         patch.object(config, "DEFAULT_MODEL", "claude-sonnet-4-20250514"):
        payload = build_anthropic_payload({
            "model": "gpt-4o",
            "input": "hello",
            "instructions": "be helpful",
            "max_output_tokens": 1024,
        })
        assert "claude" in payload["model"] or payload["model"] == "claude-sonnet-4-20250514"
        assert payload["system"] == "be helpful"
        assert payload["messages"][-1]["role"] == "user"
        assert payload["max_tokens"] == 1024
    print("  [ok] Anthropic request conversion")


def test_anthropic_message_mapping():
    system, msgs = chat_messages_to_anthropic([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "search", "arguments": '{"q":"test"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    ])
    assert system == "sys"
    assert msgs[-1]["content"][0]["type"] == "tool_result"
    print("  [ok] Anthropic message mapping")


def test_response_roundtrip():
    chat_resp = {
        "model": "deepseek-chat",
        "choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }
    result = chat_response_to_responses(chat_resp, "resp_smoke")
    assert result["output"][0]["content"][0]["text"] == "Hi"
    print("  [ok] response conversion")


def test_anthropic_response_roundtrip():
    anthropic_resp = {
        "model": "claude-sonnet-4-20250514",
        "content": [{"type": "text", "text": "Hello from Claude"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    result = anthropic_response_to_responses(anthropic_resp, "resp_anthropic")
    assert result["output"][0]["content"][0]["text"] == "Hello from Claude"
    print("  [ok] Anthropic response conversion")


def test_provider_detection():
    assert detect_provider("https://dashscope.aliyuncs.com/compatible-mode/v1") == "qwen"
    assert detect_provider("https://api.siliconflow.cn/v1") == "siliconflow"
    assert detect_provider("https://api.minimax.chat/v1") == "minimax"
    print("  [ok] provider detection")


def test_conversation_store():
    store = ConversationStore(max_entries=5, ttl_seconds=60)
    store.save("r1", [{"role": "user", "content": "a"}])
    assert store.get_messages("r1") is not None
    assert store.should_store({"store": False}) is False
    print("  [ok] conversation store")


def main():
    print("codex-switch smoke tests")
    test_health_fields()
    test_openai_conversion()
    test_anthropic_conversion()
    test_anthropic_message_mapping()
    test_response_roundtrip()
    test_anthropic_response_roundtrip()
    test_provider_detection()
    test_conversation_store()

    print("\nRunning unit tests...")
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(os.path.dirname(__file__), "..", "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print("\nAll smoke + unit tests passed.")


if __name__ == "__main__":
    main()
