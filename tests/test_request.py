import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from convert.messages import responses_input_to_messages
from convert.request import build_chat_payload, responses_tools_to_chat
from store.context import ConversationStore


class TestRequestConversion(unittest.TestCase):
    def test_string_input(self):
        msgs = responses_input_to_messages("hello")
        self.assertEqual(msgs, [{"role": "user", "content": "hello"}])

    def test_function_call_output(self):
        msgs = responses_input_to_messages([
            {"type": "function_call_output", "call_id": "call_1", "output": "result"},
        ])
        self.assertEqual(msgs[0]["role"], "tool")
        self.assertEqual(msgs[0]["tool_call_id"], "call_1")

    def test_tools_conversion(self):
        tools = responses_tools_to_chat([
            {"type": "function", "name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}},
        ])
        self.assertEqual(tools[0]["function"]["name"], "get_weather")

    def test_model_mapping(self):
        with patch.object(config, "BASE_URL", "https://api.deepseek.com/v1"), \
             patch.object(config, "DEFAULT_MODEL", "deepseek-chat"):
            payload = build_chat_payload({"model": "gpt-4o", "input": "hi"})
            self.assertEqual(payload["model"], "deepseek-chat")

    def test_max_output_tokens(self):
        payload = build_chat_payload({"model": "deepseek-chat", "input": "hi", "max_output_tokens": 512})
        self.assertEqual(payload["max_tokens"], 512)

    def test_instructions_to_system(self):
        payload = build_chat_payload({"model": "deepseek-chat", "instructions": "Be helpful", "input": "hi"})
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "Be helpful"})
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "hi"})

    def test_previous_response_id(self):
        store = ConversationStore(max_entries=10, ttl_seconds=3600)
        store.save("resp_prev", [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
        ])
        from store import context as store_context
        original = store_context.conversation_store
        store_context.conversation_store = store
        try:
            payload = build_chat_payload({
                "model": "deepseek-chat",
                "previous_response_id": "resp_prev",
                "input": "follow up",
            })
            self.assertEqual(len(payload["messages"]), 4)
            self.assertEqual(payload["messages"][-1], {"role": "user", "content": "follow up"})
        finally:
            store_context.conversation_store = original

    def test_store_false_skips_history(self):
        store = ConversationStore(max_entries=10, ttl_seconds=3600)
        store.save("resp_prev", [{"role": "user", "content": "old"}])
        from store import context as store_context
        original = store_context.conversation_store
        store_context.conversation_store = store
        try:
            payload = build_chat_payload({
                "model": "deepseek-chat",
                "previous_response_id": "resp_prev",
                "input": "new",
                "store": False,
            })
            self.assertEqual(payload["messages"], [{"role": "user", "content": "new"}])
        finally:
            store_context.conversation_store = original


class TestMoonshotProfile(unittest.TestCase):
    def test_max_completion_tokens(self):
        with patch.object(config, "BASE_URL", "https://api.moonshot.cn/v1"):
            payload = build_chat_payload({
                "model": "moonshot-v1-8k",
                "input": "hi",
                "max_output_tokens": 100,
            })
            self.assertIn("max_completion_tokens", payload)
            self.assertEqual(payload["max_completion_tokens"], 100)
            self.assertNotIn("max_tokens", payload)

    def test_tool_choice_downgrade(self):
        with patch.object(config, "BASE_URL", "https://api.moonshot.cn/v1"):
            payload = build_chat_payload({
                "model": "moonshot-v1-8k",
                "input": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": {}}],
                "tool_choice": {"type": "function", "name": "f"},
            })
            self.assertEqual(payload["tool_choice"], "auto")


class TestGlmProfile(unittest.TestCase):
    def test_flatten_content_arrays(self):
        with patch.object(config, "BASE_URL", "https://open.bigmodel.cn/api/paas/v4"):
            payload = build_chat_payload({
                "model": "glm-4",
                "input": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            })
            user_msg = payload["messages"][-1]
            self.assertIsInstance(user_msg["content"], str)
            self.assertEqual(user_msg["content"], "hello")


class TestDeepSeekProfile(unittest.TestCase):
    def test_reasoning_model_switch(self):
        with patch.object(config, "BASE_URL", "https://api.deepseek.com/v1"), \
             patch.object(config, "DEFAULT_MODEL", "deepseek-chat"), \
             patch.object(config, "REASONING_MODEL", "deepseek-reasoner"):
            payload = build_chat_payload({
                "model": "deepseek-chat",
                "input": "think",
                "reasoning": {"effort": "medium"},
            })
            self.assertEqual(payload["model"], "deepseek-reasoner")


if __name__ == "__main__":
    unittest.main()
