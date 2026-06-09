import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convert.response import (
    assistant_message_from_chat,
    assistant_message_from_output,
    chat_response_to_responses,
)
from store.context import ConversationStore


class TestResponseConversion(unittest.TestCase):
    def test_text_response(self):
        chat_resp = {
            "model": "deepseek-chat",
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        result = chat_response_to_responses(chat_resp, "resp_test")
        self.assertEqual(result["id"], "resp_test")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["output"][0]["type"], "message")
        self.assertEqual(result["output"][0]["content"][0]["text"], "Hello!")
        self.assertEqual(result["usage"]["input_tokens"], 10)

    def test_tool_call_response(self):
        chat_resp = {
            "model": "deepseek-chat",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Beijing"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        result = chat_response_to_responses(chat_resp, "resp_tool")
        self.assertEqual(result["output"][0]["type"], "function_call")
        self.assertEqual(result["output"][0]["name"], "get_weather")

    def test_assistant_message_from_chat(self):
        chat_resp = {
            "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
        }
        msg = assistant_message_from_chat(chat_resp)
        self.assertEqual(msg, {"role": "assistant", "content": "Hi"})

    def test_assistant_message_from_output(self):
        output = [{
            "type": "function_call",
            "call_id": "call_1",
            "name": "search",
            "arguments": "{}",
        }]
        msg = assistant_message_from_output(output)
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "search")


class TestConversationStore(unittest.TestCase):
    def test_lru_eviction(self):
        store = ConversationStore(max_entries=2, ttl_seconds=3600)
        store.save("a", [{"role": "user", "content": "a"}])
        store.save("b", [{"role": "user", "content": "b"}])
        store.save("c", [{"role": "user", "content": "c"}])
        self.assertIsNone(store.get_messages("a"))
        self.assertIsNotNone(store.get_messages("b"))
        self.assertIsNotNone(store.get_messages("c"))

    def test_ttl_expiry(self):
        import time
        store = ConversationStore(max_entries=10, ttl_seconds=1)
        store.save("x", [{"role": "user", "content": "x"}])
        store._entries["x"].created_at = time.time() - 2
        self.assertIsNone(store.get_messages("x"))


if __name__ == "__main__":
    unittest.main()
