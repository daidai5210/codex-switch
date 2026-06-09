"""Per-key concurrency limits via asyncio semaphores."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from router.backend import Backend


class ConcurrencyLimiter:
  def __init__(self):
    self._semaphores: dict[str, asyncio.Semaphore] = {}
    self._limits: dict[str, int] = {}

  def register_backend(self, backend: Backend) -> None:
    if backend.max_concurrency <= 0:
      return
    for key in backend.keys:
      slot = f"{backend.name}:{key[-8:]}"
      self._limits[slot] = backend.max_concurrency
      if slot not in self._semaphores:
        self._semaphores[slot] = asyncio.Semaphore(backend.max_concurrency)

  def slot_id(self, backend_name: str, key: str) -> str:
    return f"{backend_name}:{key[-8:]}"

  @asynccontextmanager
  async def acquire(self, backend_name: str, key: str, max_concurrency: int) -> AsyncIterator[None]:
    if max_concurrency <= 0:
      yield
      return
    slot = self.slot_id(backend_name, key)
    sem = self._semaphores.get(slot)
    if sem is None:
      sem = asyncio.Semaphore(max_concurrency)
      self._semaphores[slot] = sem
    await sem.acquire()
    try:
      yield
    finally:
      sem.release()


concurrency_limiter = ConcurrencyLimiter()
