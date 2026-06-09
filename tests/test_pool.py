import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router.backend import Backend
from router.model_spec import ModelSpec
from router.pool import AccountPool, FAILOVER_STATUSES


class TestAccountPool(unittest.TestCase):
    def _pool(self, strategy: str, keys: list[str]) -> AccountPool:
        backend = Backend(
            name="test",
            url="https://api.example.com/v1",
            protocol="openai",
            model_specs=[ModelSpec("m1")],
            keys=keys,
            strategy=strategy,
        )
        return AccountPool(backend)

    def test_round_robin_cycles_keys(self):
        pool = self._pool("round_robin", ["k1", "k2", "k3"])
        picks = [pool.acquire() for _ in range(6)]
        self.assertEqual(picks, ["k1", "k2", "k3", "k1", "k2", "k3"])

    def test_failover_yields_all_keys(self):
        pool = self._pool("failover", ["k1", "k2"])
        first = pool.acquire()
        retries = list(pool.failover_keys(exclude=first))
        self.assertEqual(len(retries), 1)
        self.assertNotEqual(retries[0], first)

    def test_least_busy_prefers_idle_key(self):
        pool = self._pool("least_busy", ["k1", "k2"])
        pool.mark_busy("k1", 5)
        self.assertEqual(pool.acquire(), "k2")

    def test_failover_statuses(self):
        self.assertIn(429, FAILOVER_STATUSES)
        self.assertIn(503, FAILOVER_STATUSES)


if __name__ == "__main__":
    unittest.main()
