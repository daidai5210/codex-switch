import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convert.chat_anthropic import (
    anthropic_messages_to_chat,
    anthropic_request_to_chat,
    anthropic_response_to_chat,
    chat_request_to_anthropic,
    chat_response_to_anthropic,
)


class TestChatAnthropicRequest(unittest.TestCase):
    def test_chat_to_anthropic_basic(self):
        payload = chat_request_to_anthropic({
            "model": "claude-sonnet",
            "messages": [
                {"role": "system", "content": "Be helpful"},
                {"role": "user", "content": "Hi"},
            ],
            "max_tokens": 1024,
        })
        self.assertEqual(payload["system"], "Be helpful")
        self.assertEqual(payload["messages"][-1]["content"], "Hi")
        self.assertEqual(payload["max_tokens"], 1024)

    def test_anthropic_to_chat_basic(self):
        payload = anthropic_request_to_chat({
            "model": "gpt-4o",
            "system": "You are helpful",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 512,
        })
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][-1]["content"], "Hello")

    def test_tool_roundtrip(self):
        chat_body = {
            "model": "m",
            "messages": [
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q":"x"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            ],
        }
        anthropic = chat_request_to_anthropic(chat_body)
        self.assertEqual(anthropic["messages"][0]["content"][0]["type"], "tool_use")
        self.assertEqual(anthropic["messages"][1]["content"][0]["type"], "tool_result")

        back = anthropic_request_to_chat(anthropic)
        self.assertEqual(back["messages"][-1]["role"], "tool")


class TestChatAnthropicResponse(unittest.TestCase):
    def test_chat_to_anthropic_response(self):
        resp = chat_response_to_anthropic({
            "id": "c1",
            "model": "m",
            "choices": [{
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        })
        self.assertEqual(resp["content"][0]["text"], "Hello")
        self.assertEqual(resp["usage"]["input_tokens"], 3)

    def test_anthropic_to_chat_response(self):
        resp = anthropic_response_to_chat({
            "id": "msg_1",
            "model": "claude",
            "content": [{"type": "text", "text": "Hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "output_tokens": 1},
        })
        self.assertEqual(resp["choices"][0]["message"]["content"], "Hi")
        self.assertEqual(resp["usage"]["prompt_tokens"], 4)

    def test_tool_use_response(self):
        resp = chat_response_to_anthropic({
            "model": "m",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run", "arguments": '{"x":1}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {},
        })
        self.assertEqual(resp["content"][0]["type"], "tool_use")
        self.assertEqual(resp["stop_reason"], "tool_use")


class TestAnthropicMessagesToChat(unittest.TestCase):
    def test_tool_result_conversion(self):
        msgs = anthropic_messages_to_chat(None, [{
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}],
        }])
        self.assertEqual(msgs[0]["role"], "tool")
        self.assertEqual(msgs[0]["tool_call_id"], "tu_1")


if __name__ == "__main__":
    unittest.main()
