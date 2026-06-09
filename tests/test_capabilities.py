import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router.backend import Backend, BackendRegistry, CapabilityError, ModelNotFoundError
from router.model_spec import ModelSpec
from router.request_analysis import analyze_request
from router.selector import Selector


class TestRequestAnalysis(unittest.TestCase):
    def test_text_only_chat(self):
        profile = analyze_request("chat", {
            "messages": [{"role": "user", "content": "hello world"}],
        })
        self.assertFalse(profile.has_images)
        self.assertGreater(profile.estimated_tokens, 0)

    def test_image_in_chat(self):
        profile = analyze_request("chat", {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            }],
        })
        self.assertTrue(profile.has_images)
        self.assertEqual(profile.image_count, 1)

    def test_image_in_responses(self):
        profile = analyze_request("responses", {
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_image", "image_url": "data:image/png;base64,abc"}],
            }],
        })
        self.assertTrue(profile.has_images)

    def test_anthropic_image_block(self):
        profile = analyze_request("anthropic", {
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "abc"},
                }],
            }],
        })
        self.assertTrue(profile.has_images)


class TestCapabilityRouting(unittest.TestCase):
    def _registry(self) -> BackendRegistry:
        b1 = Backend(
            name="text-only",
            url="https://a/v1",
            protocol="openai",
            model_specs=[
                ModelSpec("small-text", context_window=32_000, vision=False),
                ModelSpec("large-text", context_window=200_000, vision=False),
            ],
            keys=["k1"],
        )
        b2 = Backend(
            name="vision",
            url="https://b/v1",
            protocol="openai",
            model_specs=[
                ModelSpec("vl-a", context_window=128_000, vision=True),
                ModelSpec("vl-b", context_window=128_000, vision=True),
            ],
            keys=["k2"],
        )
        return BackendRegistry([b1, b2], default_name="text-only")

    def test_explicit_model_fits(self):
        reg = self._registry()
        backend, spec = reg.resolve_explicit("large-text", needs_vision=False, estimated_tokens=50_000)
        self.assertEqual(spec.name, "large-text")
        self.assertEqual(backend.name, "text-only")

    def test_explicit_context_too_large_raises(self):
        reg = self._registry()
        with self.assertRaises(CapabilityError):
            reg.resolve_explicit("small-text", needs_vision=False, estimated_tokens=100_000)

    def test_explicit_unknown_model_raises(self):
        reg = self._registry()
        with self.assertRaises(ModelNotFoundError):
            reg.resolve_explicit("nonexistent", needs_vision=False, estimated_tokens=1000)

    def test_auto_picks_capable_model(self):
        reg = self._registry()
        with patch("router.backend.random.choice", side_effect=lambda xs: xs[0]):
            backend, spec = reg.resolve_auto(needs_vision=False, estimated_tokens=1000)
        self.assertIn(spec.name, ("small-text", "large-text", "vl-a", "vl-b"))

    def test_auto_vision_routes_to_vision_model(self):
        reg = self._registry()
        with patch("router.backend.random.choice", side_effect=lambda xs: xs[0]):
            backend, spec = reg.resolve_auto(needs_vision=True, estimated_tokens=1000)
        self.assertTrue(spec.vision)
        self.assertEqual(backend.name, "vision")

    def test_auto_no_capable_model_raises(self):
        reg = self._registry()
        with self.assertRaises(CapabilityError):
            reg.resolve_auto(needs_vision=True, estimated_tokens=500_000)

    def test_explicit_image_on_text_model_raises(self):
        reg = self._registry()
        with self.assertRaises(CapabilityError):
            reg.resolve_explicit("small-text", needs_vision=True, estimated_tokens=1000)

    def test_selector_auto_mode(self):
        reg = self._registry()
        sel = Selector(reg)
        route = sel.select("chat", {
            "model": "ark-auto",
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(route.routing_mode, "auto")
        self.assertTrue(route.auto_routed)
        sel.release_busy(route)

    def test_selector_explicit_mode(self):
        reg = self._registry()
        sel = Selector(reg)
        route = sel.select("chat", {
            "model": "large-text",
            "messages": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(route.routing_mode, "explicit")
        self.assertEqual(route.model, "large-text")
        sel.release_busy(route)

    def test_selector_unknown_openai_model_falls_back_to_pool(self):
        reg = self._registry()
        sel = Selector(reg)
        route = sel.select("responses", {
            "model": "gpt-5.4",
            "input": "hello",
            "stream": True,
        })
        self.assertEqual(route.routing_mode, "auto")
        self.assertTrue(route.auto_routed)
        self.assertIn(route.model, ("small-text", "large-text", "vl-a", "vl-b"))
        sel.release_busy(route)


if __name__ == "__main__":
    unittest.main()
