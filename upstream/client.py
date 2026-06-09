import asyncio
import logging
from typing import AsyncIterator

import httpx

log = logging.getLogger("codex-switch")

RETRYABLE_STATUS = frozenset({429, 502, 503})
STREAM_READ_ERRORS = (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError)


class UpstreamClient:
    """HTTP client with exponential-backoff retry for transient upstream failures."""

    def __init__(
        self,
        max_retries: int = 2,
        timeout: float = 120.0,
        stream_read_timeout: float = 300.0,
    ):
        self.max_retries = max_retries
        self.timeout = timeout
        self.stream_read_timeout = stream_read_timeout

    def _backoff(self, attempt: int) -> float:
        return min(2 ** attempt, 8)

    def _timeout(self, *, streaming: bool = False) -> httpx.Timeout:
        read = self.stream_read_timeout if streaming else self.timeout
        return httpx.Timeout(connect=30.0, read=read, write=30.0, pool=30.0)

    async def post(self, url: str, *, json: dict, headers: dict) -> httpx.Response:
        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=self._timeout(), trust_env=False) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, json=json, headers=headers)
                    if resp.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                        wait = self._backoff(attempt)
                        log.warning(
                            "upstream %d on POST %s, retry %d/%d in %.1fs",
                            resp.status_code, url, attempt + 1, self.max_retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    return resp
                except (httpx.TimeoutException, httpx.ConnectError) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        wait = self._backoff(attempt)
                        log.warning(
                            "upstream error %s on POST %s, retry %d/%d in %.1fs",
                            type(exc).__name__, url, attempt + 1, self.max_retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    raise
        if last_exc:
            raise last_exc
        raise RuntimeError("unreachable")

    async def stream_post(
        self, url: str, *, json: dict, headers: dict
    ) -> AsyncIterator[httpx.Response]:
        """Open a streaming POST with retry on connection / pre-stream failures."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            client = httpx.AsyncClient(timeout=self._timeout(streaming=True), trust_env=False)
            try:
                ctx = client.stream("POST", url, json=json, headers=headers)
                upstream = await ctx.__aenter__()
                if upstream.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                    await upstream.aread()
                    await ctx.__aexit__(None, None, None)
                    await client.aclose()
                    wait = self._backoff(attempt)
                    log.warning(
                        "upstream %d on stream POST %s, retry %d/%d in %.1fs",
                        upstream.status_code, url, attempt + 1, self.max_retries, wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                try:
                    yield upstream
                finally:
                    await ctx.__aexit__(None, None, None)
                    await client.aclose()
                return
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                await client.aclose()
                if attempt < self.max_retries:
                    wait = self._backoff(attempt)
                    log.warning(
                        "upstream error %s on stream POST %s, retry %d/%d in %.1fs",
                        type(exc).__name__, url, attempt + 1, self.max_retries, wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                raise
        if last_exc:
            raise last_exc

    async def get(self, url: str, *, headers: dict) -> httpx.Response:
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            return await client.get(url, headers=headers)
