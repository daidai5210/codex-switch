import asyncio
import json
import os
import sys
import unittest
from unittest.mock import MagicMock

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convert.streaming import stream_chat_to_responses
from upstream.client import UpstreamClient


def _parse_events(events: list[str]) -> list[tuple[str, dict]]:
    parsed = []
    for raw in events:
        event_type = ""
        data = {}
        for line in raw.strip().splitlines():
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        parsed.append((event_type, data))
    return parsed


class TestStreamingErrorHandling(unittest.TestCase):
    def test_read_error_after_partial_text_emits_failed(self):
        async def aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"Hello"}}]}'
            raise httpx.ReadError("connection closed")

        upstream = MagicMock()
        upstream.aiter_lines = aiter_lines

        async def collect():
            return [event async for event in stream_chat_to_responses(upstream, "resp_err", "test-model")]

        events = asyncio.run(collect())
        parsed = _parse_events(events)
        event_types = [t for t, _ in parsed]

        self.assertIn("response.created", event_types)
        self.assertIn("response.output_text.delta", event_types)
        self.assertIn("response.failed", event_types)
        self.assertNotIn("response.completed", event_types)

        failed = next(data for t, data in parsed if t == "response.failed")
        self.assertEqual(failed["response"]["status"], "incomplete")
        self.assertEqual(failed["response"]["error"]["code"], "ReadError")
        self.assertEqual(failed["response"]["output"][0]["content"][0]["text"], "Hello")

    def test_read_error_before_content_emits_failed(self):
        async def aiter_lines():
            raise httpx.RemoteProtocolError("peer closed connection")
            yield ""  # pragma: no cover - makes this an async generator

        upstream = MagicMock()
        upstream.aiter_lines = aiter_lines

        async def collect():
            return [event async for event in stream_chat_to_responses(upstream, "resp_empty", "test-model")]

        events = asyncio.run(collect())
        parsed = _parse_events(events)
        failed = next(data for t, data in parsed if t == "response.failed")

        self.assertEqual(failed["response"]["status"], "failed")
        self.assertEqual(failed["response"]["output"], [])

    def test_normal_stream_still_completes(self):
        async def aiter_lines():
            yield 'data: {"choices":[{"delta":{"content":"OK"}}]}'
            yield "data: [DONE]"

        upstream = MagicMock()
        upstream.aiter_lines = aiter_lines

        async def collect():
            return [event async for event in stream_chat_to_responses(upstream, "resp_ok", "test-model")]

        events = asyncio.run(collect())
        event_types = [t for t, _ in _parse_events(events)]
        self.assertIn("response.completed", event_types)
        self.assertNotIn("response.failed", event_types)
        self.assertIn("response.content_part.added", event_types)
        self.assertIn("response.content_part.done", event_types)

    def test_reasoning_first_stream_codex_order(self):
        """Reasoning models must register output item before reasoning deltas."""
        async def aiter_lines():
            yield 'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}'
            yield 'data: {"choices":[{"delta":{"reasoning_content":"ing"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"answer"}}]}'
            yield "data: [DONE]"

        upstream = MagicMock()
        upstream.aiter_lines = aiter_lines

        async def collect():
            return [event async for event in stream_chat_to_responses(upstream, "resp_r", "glm-5")]

        events = asyncio.run(collect())
        event_types = [t for t, _ in _parse_events(events)]

        reasoning_added = event_types.index("response.output_item.added")
        first_reasoning_delta = event_types.index("response.reasoning_summary_text.delta")
        self.assertLess(reasoning_added, first_reasoning_delta)

        self.assertIn("response.reasoning_summary_text.done", event_types)
        self.assertIn("response.reasoning_summary_part.done", event_types)
        self.assertIn("response.completed", event_types)

        completed = next(data for t, data in _parse_events(events) if t == "response.completed")
        self.assertEqual(completed["response"]["status"], "completed")
        output_types = [item["type"] for item in completed["response"]["output"]]
        self.assertIn("reasoning", output_types)
        self.assertIn("message", output_types)

    def test_reasoning_only_then_tools(self):
        async def aiter_lines():
            yield 'data: {"choices":[{"delta":{"reasoning_content":"plan"}}]}'
            yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"shell","arguments":""}}]}}]}'
            yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}'
            yield "data: [DONE]"

        upstream = MagicMock()
        upstream.aiter_lines = aiter_lines

        async def collect():
            return [event async for event in stream_chat_to_responses(upstream, "resp_tools", "deepseek")]

        events = asyncio.run(collect())
        event_types = [t for t, _ in _parse_events(events)]

        reasoning_done = event_types.index("response.output_item.done")
        tool_added = next(
            i for i, t in enumerate(event_types)
            if t == "response.output_item.added" and _parse_events(events)[i][1]["item"]["type"] == "function_call"
        )
        self.assertLess(reasoning_done, tool_added)
        self.assertIn("response.completed", event_types)


class TestUpstreamStreamTimeout(unittest.TestCase):
    def test_streaming_uses_longer_read_timeout(self):
        client = UpstreamClient(timeout=120.0, stream_read_timeout=300.0)
        stream_timeout = client._timeout(streaming=True)
        default_timeout = client._timeout(streaming=False)
        self.assertEqual(stream_timeout.read, 300.0)
        self.assertEqual(default_timeout.read, 120.0)


if __name__ == "__main__":
    unittest.main()
