import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from router.backend import Backend, BackendRegistry, load_backends_file, reset_registry
from router.model_spec import ModelSpec
from router.handler import build_upstream_payload, convert_upstream_response
from router.selector import RouteSelection, Selector


class TestBackendRegistry(unittest.TestCase):
    def test_model_routing(self):
        b1 = Backend(name="a", url="https://a/v1", protocol="openai", model_specs=[ModelSpec("m1")], keys=["k1"])
        b2 = Backend(name="b", url="https://b/v1", protocol="openai", model_specs=[ModelSpec("m2")], keys=["k2"])
        reg = BackendRegistry([b1, b2], default_name="a")
        self.assertEqual(reg.resolve("m2").name, "b")
        self.assertEqual(reg.resolve("unknown").name, "a")

    def test_load_yaml_backends(self):
        yaml_content = """
default_backend: second
backends:
  - name: first
    url: https://api.one.com/v1
    protocol: openai
    models: [model-a]
    keys: [sk-one]
    strategy: round_robin
  - name: second
    url: https://api.two.com/v1
    protocol: anthropic
    models: [model-b]
    keys: [sk-two]
    strategy: failover
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write(yaml_content)
            path = f.name
        try:
            backends, default, _catalog, _auto = load_backends_file(path)
            self.assertEqual(len(backends), 2)
            self.assertEqual(default, "second")
            self.assertEqual(backends[1].protocol, "anthropic")
        finally:
            Path(path).unlink(missing_ok=True)


class TestProtocolRouting(unittest.TestCase):
    def _selection(self, client: str, backend_proto: str) -> RouteSelection:
        backend = Backend(
            name="test",
            url="https://api.example.com/v1",
            protocol=backend_proto,
            model_specs=[ModelSpec("test-model")],
            keys=["sk-test"],
        )
        return RouteSelection(
            backend=backend,
            api_key="sk-test",
            client_protocol=client,
            model="test-model",
        )

    def test_responses_to_openai_payload(self):
        sel = self._selection("responses", "openai")
        with patch.object(config, "BASE_URL", "https://api.example.com/v1"):
            payload = build_upstream_payload(sel, {"model": "test-model", "input": "hi"})
        self.assertIn("messages", payload)

    def test_responses_to_anthropic_payload(self):
        sel = self._selection("responses", "anthropic")
        payload = build_upstream_payload(sel, {"model": "test-model", "input": "hi"})
        self.assertIn("messages", payload)
        self.assertIn("max_tokens", payload)

    def test_chat_to_anthropic_payload(self):
        sel = self._selection("chat", "anthropic")
        payload = build_upstream_payload(sel, {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(payload["messages"][-1]["role"], "user")

    def test_anthropic_to_chat_payload(self):
        sel = self._selection("anthropic", "openai")
        payload = build_upstream_payload(sel, {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        })
        self.assertEqual(payload["messages"][-1]["role"], "user")

    def test_response_conversion_matrix(self):
        chat_resp = {
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
            "usage": {},
        }
        sel = self._selection("anthropic", "openai")
        out = convert_upstream_response(sel, chat_resp)
        self.assertEqual(out["type"], "message")

        sel2 = self._selection("chat", "anthropic")
        anthropic_resp = {
            "model": "m",
            "content": [{"type": "text", "text": "y"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "stop_reason": "end_turn",
        }
        out2 = convert_upstream_response(sel2, anthropic_resp)
        self.assertEqual(out2["choices"][0]["message"]["content"], "y")


class TestSelector(unittest.TestCase):
    def tearDown(self):
        reset_registry()

    def test_select_picks_backend_by_model(self):
        backends = [
            Backend(name="ds", url="https://ds/v1", protocol="openai", model_specs=[ModelSpec("deepseek-chat")], keys=["k1"]),
            Backend(name="mm", url="https://mm/v1", protocol="openai", model_specs=[ModelSpec("MiniMax-M3")], keys=["k2"]),
        ]
        reg = BackendRegistry(backends)
        sel = Selector(reg)
        route = sel.select("chat", {"model": "MiniMax-M3", "messages": []})
        self.assertEqual(route.backend.name, "mm")
        sel.release_busy(route)


if __name__ == "__main__":
    unittest.main()
