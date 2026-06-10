import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router.routing_mode import (
    POOL_MODEL_ID,
    is_auto_model,
    pool_protocol_for_client,
    should_use_ark_auto_pool,
)


class TestRoutingMode(unittest.TestCase):
    def test_ark_auto_is_pool(self):
        self.assertTrue(is_auto_model("ark-auto"))
        self.assertTrue(is_auto_model("ARK-AUTO"))

    def test_plain_auto_is_not_pool(self):
        self.assertFalse(is_auto_model("auto"))

    def test_empty_is_not_pool(self):
        self.assertFalse(is_auto_model(""))
        self.assertFalse(is_auto_model(None))

    def test_pool_model_id(self):
        self.assertEqual(POOL_MODEL_ID, "ark-auto")

    def test_unknown_model_uses_pool(self):
        self.assertTrue(should_use_ark_auto_pool("gpt-5.4", model_registered=False))
        self.assertTrue(should_use_ark_auto_pool("gpt-5.4-mini", model_registered=False))

    def test_configured_model_uses_explicit(self):
        self.assertFalse(should_use_ark_auto_pool("MiniMax-M3", model_registered=True))

    def test_pool_protocol_for_responses(self):
        self.assertEqual(pool_protocol_for_client("responses"), "openai")

    def test_pool_protocol_for_chat(self):
        self.assertEqual(pool_protocol_for_client("chat"), "openai")

    def test_pool_protocol_for_anthropic(self):
        self.assertEqual(pool_protocol_for_client("anthropic"), "anthropic")


if __name__ == "__main__":
    unittest.main()
