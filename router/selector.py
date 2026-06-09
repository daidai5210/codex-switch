"""Select backend + API key for a request."""

from __future__ import annotations

from dataclasses import dataclass

from router.backend import Backend, BackendRegistry, load_backends
from router.concurrency import concurrency_limiter
from router.pool import AccountPool, FAILOVER_STATUSES


CLIENT_PROTOCOLS = frozenset({"responses", "chat", "anthropic"})


@dataclass
class RouteSelection:
    backend: Backend
    api_key: str
    client_protocol: str
    model: str

    @property
    def backend_protocol(self) -> str:
        return self.backend.protocol

    def needs_conversion(self) -> bool:
        if self.client_protocol == "responses":
            return True
        return self.client_protocol != self.backend_protocol

    def upstream_url(self) -> str:
        return self.backend.upstream_url()


class Selector:
    def __init__(self, registry: BackendRegistry | None = None):
        self.registry = registry or load_backends()
        self._pools: dict[str, AccountPool] = {}
        for b in self.registry.backends:
            self._pools[b.name] = AccountPool(b)
            concurrency_limiter.register_backend(b)

    def pool_for(self, backend: Backend) -> AccountPool:
        return self._pools[backend.name]

    def select(self, client_protocol: str, body: dict) -> RouteSelection:
        if client_protocol not in CLIENT_PROTOCOLS:
            raise ValueError(f"unknown client protocol: {client_protocol}")
        model = str(body.get("model") or "")
        backend = self.registry.resolve(model or None)
        pool = self.pool_for(backend)
        api_key = pool.acquire()
        pool.mark_busy(api_key, 1)
        return RouteSelection(
            backend=backend,
            api_key=api_key,
            client_protocol=client_protocol,
            model=model or backend.models[0] if backend.models else "",
        )

    def release_busy(self, selection: RouteSelection) -> None:
        self.pool_for(selection.backend).mark_busy(selection.api_key, -1)

    def failover_key(self, selection: RouteSelection, status_code: int) -> str | None:
        if status_code not in FAILOVER_STATUSES:
            return None
        pool = self.pool_for(selection.backend)
        if selection.backend.strategy not in ("failover", "round_robin", "least_busy"):
            return None
        for key in pool.failover_keys(exclude=selection.api_key):
            return key
        return None
