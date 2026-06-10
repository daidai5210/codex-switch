"""Select backend + API key for a request."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from router.backend import Backend, BackendRegistry, CapabilityError, ModelNotFoundError, load_backends
from router.concurrency import concurrency_limiter
from router.pool import AccountPool, FAILOVER_STATUSES
from router.request_analysis import RequestProfile, analyze_request
from router.routing_mode import is_auto_model, should_use_ark_auto_pool

log = logging.getLogger("codex-switch")

CLIENT_PROTOCOLS = frozenset({"responses", "chat", "anthropic"})


@dataclass
class RouteSelection:
    backend: Backend
    api_key: str
    client_protocol: str
    model: str
    requested_model: str = ""
    profile: RequestProfile | None = None
    auto_routed: bool = False
    routing_mode: str = "explicit"  # explicit | auto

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

        profile = analyze_request(client_protocol, body)
        requested_model = str(body.get("model") or "")

        use_pool = should_use_ark_auto_pool(
            requested_model,
            model_registered=self.registry.has_model(requested_model),
        )

        if use_pool:
            if (
                requested_model
                and not is_auto_model(requested_model)
                and not self.registry.has_model(requested_model)
            ):
                log.info("unknown model %s → ark-auto pool", requested_model)
            backend, spec = self.registry.resolve_auto(
                client_protocol=client_protocol,
                needs_vision=profile.has_images,
                estimated_tokens=profile.estimated_tokens,
            )
            routing_mode = "auto"
            auto_routed = True
        else:
            backend, spec = self.registry.resolve_explicit(
                requested_model,
                needs_vision=profile.has_images,
                estimated_tokens=profile.estimated_tokens,
            )
            routing_mode = "explicit"
            auto_routed = False

        pool = self.pool_for(backend)
        api_key = pool.acquire()
        pool.mark_busy(api_key, 1)

        log.info(
            "route mode=%s client=%s backend=%s model=%s (requested=%s vision=%s tokens~%d)",
            routing_mode, client_protocol, backend.name, spec.name,
            requested_model or "-", profile.has_images, profile.estimated_tokens,
        )

        return RouteSelection(
            backend=backend,
            api_key=api_key,
            client_protocol=client_protocol,
            model=spec.name,
            requested_model=requested_model,
            profile=profile,
            auto_routed=auto_routed,
            routing_mode=routing_mode,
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

    def acquire_auto_route(
        self,
        client_protocol: str,
        body: dict,
        profile: RequestProfile,
        *,
        requested_model: str,
        exclude: set[tuple[str, str]] | None = None,
    ) -> RouteSelection:
        """Pick another ark-auto backend/model (e.g. after context overflow)."""
        backend, spec = self.registry.resolve_auto(
            client_protocol=client_protocol,
            needs_vision=profile.has_images,
            estimated_tokens=profile.estimated_tokens,
            exclude=exclude,
        )
        pool = self.pool_for(backend)
        api_key = pool.acquire()
        log.warning(
            "ark-auto reroute → %s on %s (tokens~%d)",
            spec.name, backend.name, profile.estimated_tokens,
        )
        return RouteSelection(
            backend=backend,
            api_key=api_key,
            client_protocol=client_protocol,
            model=spec.name,
            requested_model=requested_model,
            profile=profile,
            auto_routed=True,
            routing_mode="auto",
        )


__all__ = [
    "Selector",
    "RouteSelection",
    "CapabilityError",
    "ModelNotFoundError",
    "CLIENT_PROTOCOLS",
]
