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


class TestUpstreamStreamTimeout(unittest.TestCase):
    def test_streaming_uses_longer_read_timeout(self):
        client = UpstreamClient(timeout=120.0, stream_read_timeout=300.0)
        stream_timeout = client._timeout(streaming=True)
        default_timeout = client._timeout(streaming=False)
        self.assertEqual(stream_timeout.read, 300.0)
        self.assertEqual(default_timeout.read, 120.0)


if __name__ == "__main__":
    unittest.main()
