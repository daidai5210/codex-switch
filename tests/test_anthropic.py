import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from convert.anthropic_request import build_anthropic_payload, chat_messages_to_anthropic
from convert.anthropic_response import anthropic_response_to_responses, assistant_message_from_anthropic


class TestAnthropicRequest(unittest.TestCase):
    def test_basic_payload(self):
        with patch.object(config, "UPSTREAM_PROTOCOL", "anthropic"), \
             patch.object(config, "DEFAULT_MODEL", "claude-sonnet-4-20250514"):
            payload = build_anthropic_payload({
                "model": "gpt-4o",
                "instructions": "You are helpful",
                "input": "Hello",
                "max_output_tokens": 2048,
            })
            self.assertEqual(payload["system"], "You are helpful")
            self.assertEqual(payload["messages"][-1]["content"], "Hello")
            self.assertEqual(payload["max_tokens"], 2048)

    def test_tool_messages(self):
        system, msgs = chat_messages_to_anthropic([
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_x",
                "type": "function",
                "function": {"name": "run", "arguments": '{"cmd":"ls"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_x", "content": "ok"},
        ])
        self.assertIsNone(system)
        self.assertEqual(msgs[0]["content"][0]["type"], "tool_use")
        self.assertEqual(msgs[1]["content"][0]["type"], "tool_result")


class TestAnthropicResponse(unittest.TestCase):
    def test_text_response(self):
        resp = anthropic_response_to_responses({
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": "Hi there"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 3},
        }, "resp_1")
        self.assertEqual(resp["output"][0]["content"][0]["text"], "Hi there")
        self.assertEqual(resp["usage"]["input_tokens"], 5)

    def test_tool_use_response(self):
        resp = anthropic_response_to_responses({
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "search", "input": {"q": "test"}}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }, "resp_2")
        self.assertEqual(resp["output"][0]["type"], "function_call")
        self.assertEqual(resp["output"][0]["name"], "search")

    def test_assistant_message_extraction(self):
        msg = assistant_message_from_anthropic({
            "content": [{"type": "text", "text": "answer"}],
        })
        self.assertEqual(msg["content"], "answer")


if __name__ == "__main__":
    unittest.main()
