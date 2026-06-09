import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upstream.client import RETRYABLE_STATUS, UpstreamClient


class TestUpstreamClient(unittest.TestCase):
    def test_retryable_status_codes(self):
        self.assertIn(429, RETRYABLE_STATUS)
        self.assertIn(502, RETRYABLE_STATUS)
        self.assertIn(503, RETRYABLE_STATUS)

    def test_backoff(self):
        client = UpstreamClient(max_retries=2)
        self.assertEqual(client._backoff(0), 1)
        self.assertEqual(client._backoff(1), 2)
        self.assertEqual(client._backoff(3), 8)


if __name__ == "__main__":
    unittest.main()
