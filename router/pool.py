"""Account pool with load-balancing strategies."""

from __future__ import annotations

import random
import threading
from typing import Iterator

from router.backend import Backend

FAILOVER_STATUSES = frozenset({429, 503})


class AccountPool:
    """Manages API keys for one backend with selectable strategy."""

    def __init__(self, backend: Backend):
        self.backend = backend
        self._keys = list(backend.keys)
        self._index = 0
        self._busy: dict[str, int] = {k: 0 for k in self._keys}
        self._lock = threading.Lock()
        self._failover_index = 0

    @property
    def keys(self) -> list[str]:
        return list(self._keys)

    def _next_round_robin(self) -> str:
        with self._lock:
            key = self._keys[self._index % len(self._keys)]
            self._index += 1
            return key

    def _next_random(self) -> str:
        return random.choice(self._keys)

    def _next_least_busy(self) -> str:
        with self._lock:
            return min(self._keys, key=lambda k: self._busy.get(k, 0))

    def acquire(self) -> str:
        """Pick a key according to backend strategy."""
        if not self._keys:
            raise RuntimeError(f"backend {self.backend.name} has no keys")
        strategy = self.backend.strategy
        if strategy == "random":
            return self._next_random()
        if strategy == "least_busy":
            return self._next_least_busy()
        if strategy in ("failover", "round_robin"):
            return self._next_round_robin()
        return self._next_round_robin()

    def failover_keys(self, exclude: str | None = None) -> Iterator[str]:
        """Yield keys for retry on 429/503 (failover / round_robin order)."""
        n = len(self._keys)
        start = self._failover_index % n if n else 0
        with self._lock:
            self._failover_index = (start + 1) % n if n else 0
        for i in range(n):
            key = self._keys[(start + i) % n]
            if key != exclude:
                yield key

    def mark_busy(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._busy[key] = max(0, self._busy.get(key, 0) + delta)
