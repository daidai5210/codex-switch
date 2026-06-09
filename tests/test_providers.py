import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from convert.request import build_chat_payload
from providers import detect_provider


class TestProviderDetection(unittest.TestCase):
    def test_qwen(self):
        self.assertEqual(detect_provider("https://dashscope.aliyuncs.com/compatible-mode/v1"), "qwen")

    def test_siliconflow(self):
        self.assertEqual(detect_provider("https://api.siliconflow.cn/v1"), "siliconflow")

    def test_minimax(self):
        self.assertEqual(detect_provider("https://api.minimax.chat/v1"), "minimax")


class TestQwenProfile(unittest.TestCase):
    def test_enable_thinking(self):
        with patch.object(config, "BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"):
            payload = build_chat_payload({
                "model": "qwen-plus",
                "input": "think",
                "reasoning": {"effort": "medium"},
            })
            self.assertTrue(payload.get("enable_thinking"))


class TestMiniMaxProfile(unittest.TestCase):
    def test_tool_choice_downgrade(self):
        with patch.object(config, "BASE_URL", "https://api.minimax.chat/v1"):
            payload = build_chat_payload({
                "model": "abab6.5s-chat",
                "input": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": {}}],
                "tool_choice": {"type": "function", "name": "f"},
            })
            self.assertEqual(payload["tool_choice"], "auto")


if __name__ == "__main__":
    unittest.main()
