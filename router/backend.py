"""Backend registry and model→backend mapping."""

from __future__ import annotations

import logging
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config
from router.model_spec import (
    DEFAULT_CONTEXT_WINDOW,
    ModelSpec,
    parse_model_entry,
    parse_models_catalog,
)

log = logging.getLogger("codex-switch")

VALID_PROTOCOLS = frozenset({"openai", "anthropic"})
VALID_STRATEGIES = frozenset({"round_robin", "random", "failover", "least_busy"})
VALID_AUTO_STRATEGIES = frozenset({"random", "round_robin"})


@dataclass
class AutoPoolConfig:
    """Models participating in model=auto load balancing."""

    strategy: str = "random"
    models: list[str] = field(default_factory=list)

    @staticmethod
    def parse(raw: dict[str, Any] | None) -> AutoPoolConfig:
        if not raw or not isinstance(raw, dict):
            return AutoPoolConfig()
        strategy = str(raw.get("strategy", "random")).lower()
        if strategy not in VALID_AUTO_STRATEGIES:
            strategy = "random"
        models = [str(m) for m in (raw.get("models") or []) if m]
        return AutoPoolConfig(strategy=strategy, models=models)


class ModelNotFoundError(Exception):
    """Requested model is not registered in backends.yaml."""

    def __init__(self, model: str):
        super().__init__(f"model not configured: {model}")
        self.model = model


class CapabilityError(Exception):
    """No backend model satisfies request requirements."""

    def __init__(self, message: str, *, needs_vision: bool = False, estimated_tokens: int = 0, model: str = ""):
        super().__init__(message)
        self.needs_vision = needs_vision
        self.estimated_tokens = estimated_tokens
        self.model = model


@dataclass
class Backend:
    name: str
    url: str
    protocol: str
    model_specs: list[ModelSpec] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    strategy: str = "round_robin"
    max_concurrency: int = 0
    weight: int = 1

    @property
    def models(self) -> list[str]:
        return [m.name for m in self.model_specs]

    def chat_url(self) -> str:
        from providers import get_provider_profile

        profile = get_provider_profile(self.url)
        path = profile.chat_completions_path().lstrip("/")
        return f"{self.url.rstrip('/')}/{path}"

    def messages_url(self) -> str:
        base = self.url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/messages"
        return f"{base}/v1/messages"

    def upstream_url(self) -> str:
        return self.messages_url() if self.protocol == "anthropic" else self.chat_url()


def _parse_backend(raw: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> Backend | None:
    name = raw.get("name")
    url = raw.get("url")
    if not name or not url:
        log.warning("skip backend missing name or url: %s", raw)
        return None

    protocol = str(raw.get("protocol", "openai")).lower()
    if protocol not in VALID_PROTOCOLS:
        log.warning("backend %s invalid protocol %s, using openai", name, protocol)
        protocol = "openai"

    strategy = str(raw.get("strategy", "round_robin")).lower()
    if strategy not in VALID_STRATEGIES:
        log.warning("backend %s invalid strategy %s, using round_robin", name, strategy)
        strategy = "round_robin"

    keys = [k for k in (raw.get("keys") or raw.get("api_keys") or []) if k]
    raw_models = raw.get("models") or []
    model_specs: list[ModelSpec] = []
    for entry in raw_models:
        spec = parse_model_entry(entry, catalog=catalog, backend_name=str(name))
        if spec:
            model_specs.append(spec)

    return Backend(
        name=str(name),
        url=str(url).rstrip("/"),
        protocol=protocol,
        model_specs=model_specs,
        keys=keys,
        strategy=strategy,
        max_concurrency=int(raw.get("max_concurrency", 0) or 0),
        weight=int(raw.get("weight", 1) or 1),
    )


def _env_fallback_backend() -> Backend:
    specs = [
        ModelSpec(name=config.DEFAULT_MODEL, context_window=DEFAULT_CONTEXT_WINDOW, vision=False, backend_name="env-default"),
        ModelSpec(name=config.REASONING_MODEL, context_window=DEFAULT_CONTEXT_WINDOW, vision=False, backend_name="env-default"),
    ]
    if config.UPSTREAM_PROTOCOL == "anthropic":
        return Backend(
            name="env-default",
            url=config.ANTHROPIC_BASE_URL.rstrip("/"),
            protocol="anthropic",
            model_specs=[s for s in specs if s.name],
            keys=[config.ANTHROPIC_API_KEY] if config.ANTHROPIC_API_KEY else [],
            strategy="failover",
            max_concurrency=0,
        )
    return Backend(
        name="env-default",
        url=config.BASE_URL.rstrip("/"),
        protocol="openai",
        model_specs=[s for s in specs if s.name],
        keys=[config.API_KEY] if config.API_KEY else [],
        strategy="failover",
        max_concurrency=0,
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        log.error("PyYAML not installed; cannot load %s", path)
        return {}

    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _load_json(path: Path) -> dict[str, Any]:
    import json

    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def load_backends_file(
    path: str | Path | None = None,
) -> tuple[list[Backend], str | None, dict[str, dict[str, Any]], AutoPoolConfig]:
    """Load backends from yaml/json."""
    file_path = Path(path or config.BACKENDS_FILE)
    if not file_path.is_file():
        log.info("no backends file at %s, using .env fallback", file_path)
        return [_env_fallback_backend()], None, {}, AutoPoolConfig()

    if file_path.suffix.lower() in (".json",):
        data = _load_json(file_path)
    else:
        data = _load_yaml(file_path)

    catalog = parse_models_catalog(data.get("models_catalog") or data.get("model_catalog") or {})
    auto_pool = AutoPoolConfig.parse(data.get("auto") or data.get("auto_pool"))
    raw_list = data.get("backends") or []
    backends: list[Backend] = []
    for raw in raw_list:
        if isinstance(raw, dict):
            b = _parse_backend(raw, catalog)
            if b and b.keys:
                backends.append(b)
            elif b:
                log.warning("backend %s has no keys, skipped", b.name)

    if not backends:
        log.warning("backends file empty or invalid, using .env fallback")
        return [_env_fallback_backend()], None, catalog, auto_pool

    default_name = data.get("default_backend")
    log.info("loaded %d backend(s) from %s", len(backends), file_path)
    return backends, str(default_name) if default_name else None, catalog, auto_pool


class BackendRegistry:
    """Maps models to backends and resolves by capability."""

    def __init__(
        self,
        backends: list[Backend],
        default_name: str | None = None,
        catalog: dict[str, dict[str, Any]] | None = None,
        auto_pool: AutoPoolConfig | None = None,
    ):
        self.backends = backends
        self.catalog = catalog or {}
        self.auto_pool = auto_pool or AutoPoolConfig()
        self._auto_rr_index = 0
        self._auto_lock = threading.Lock()
        self._by_name = {b.name: b for b in backends}
        self._model_map: dict[str, Backend] = {}
        self._spec_index: dict[str, tuple[Backend, ModelSpec]] = {}
        for b in backends:
            for spec in b.model_specs:
                self._model_map[spec.name] = b
                self._spec_index[spec.name] = (b, spec)
        if default_name and default_name in self._by_name:
            self.default = self._by_name[default_name]
        else:
            self.default = backends[0]

    def spec_for(self, model: str) -> ModelSpec | None:
        entry = self._spec_index.get(model)
        return entry[1] if entry else None

    def has_model(self, model: str | None) -> bool:
        return bool(model and model in self._spec_index)

    def backend_for_model(self, model: str) -> Backend | None:
        return self._model_map.get(model)

    def resolve(self, model: str | None) -> Backend:
        if model and model in self._model_map:
            return self._model_map[model]
        return self.default

    def all_specs(self) -> list[tuple[Backend, ModelSpec]]:
        result: list[tuple[Backend, ModelSpec]] = []
        for b in self.backends:
            for spec in b.model_specs:
                result.append((b, spec))
        return result

    def _filter_eligible(
        self,
        entries: list[tuple[Backend, ModelSpec]],
        *,
        needs_vision: bool,
        estimated_tokens: int,
    ) -> list[tuple[Backend, ModelSpec]]:
        eligible = [(b, s) for b, s in entries if s.fits(needs_vision=needs_vision, estimated_tokens=estimated_tokens)]
        if not needs_vision:
            text_eligible = [(b, s) for b, s in eligible if not s.vision]
            if text_eligible:
                eligible = text_eligible
        return eligible

    def _auto_pool_entries(self) -> list[tuple[Backend, ModelSpec]]:
        if self.auto_pool.models:
            allowed = set(self.auto_pool.models)
            return [(b, s) for b, s in self.all_specs() if s.name in allowed]
        return self.all_specs()

    def _pick_from_eligible(
        self,
        eligible: list[tuple[Backend, ModelSpec]],
        *,
        estimated_tokens: int,
    ) -> tuple[Backend, ModelSpec]:
        # Large requests: prefer the largest context window to avoid upstream 400
        large_threshold = 80_000
        if estimated_tokens >= large_threshold:
            eligible = sorted(
                eligible,
                key=lambda x: x[1].context_window if x[1].context_window > 0 else 10**12,
                reverse=True,
            )
            return eligible[0]

        if self.auto_pool.strategy == "round_robin":
            with self._auto_lock:
                idx = self._auto_rr_index % len(eligible)
                self._auto_rr_index += 1
            return eligible[idx]
        return random.choice(eligible)

    def resolve_explicit(
        self,
        model_name: str,
        *,
        needs_vision: bool,
        estimated_tokens: int,
    ) -> tuple[Backend, ModelSpec]:
        """Direct route: use exactly the requested model (no silent substitution)."""
        hint = model_name.strip()
        if not hint:
            raise ModelNotFoundError("(empty)")

        entry = self._spec_index.get(hint)
        if not entry:
            raise ModelNotFoundError(hint)

        backend, spec = entry
        if not spec.fits(needs_vision=needs_vision, estimated_tokens=estimated_tokens):
            reasons = []
            if needs_vision and not spec.vision:
                reasons.append("model does not support vision")
            if spec.context_window > 0 and estimated_tokens > spec.context_window:
                reasons.append(
                    f"estimated tokens (~{estimated_tokens}) exceeds context_window ({spec.context_window})"
                )
            detail = "; ".join(reasons) or "model cannot handle request"
            raise CapabilityError(
                f"model {hint} cannot handle request: {detail}",
                needs_vision=needs_vision,
                estimated_tokens=estimated_tokens,
                model=hint,
            )
        return backend, spec

    def resolve_auto(
        self,
        *,
        client_protocol: str = "openai",
        needs_vision: bool,
        estimated_tokens: int,
        exclude: set[tuple[str, str]] | None = None,
    ) -> tuple[Backend, ModelSpec]:
        """Auto route: load-balance across capable models in the protocol-specific auto pool."""
        from router.routing_mode import pool_protocol_for_client

        pool_protocol = pool_protocol_for_client(client_protocol)
        pool_entries = [
            (b, s) for b, s in self._auto_pool_entries() if b.protocol == pool_protocol
        ]
        eligible = self._filter_eligible(pool_entries, needs_vision=needs_vision, estimated_tokens=estimated_tokens)

        if exclude:
            eligible = [(b, s) for b, s in eligible if (b.name, s.name) not in exclude]

        if not eligible:
            raise CapabilityError(
                f"auto pool ({pool_protocol}): no model supports request "
                f"(vision={needs_vision}, estimated_tokens≈{estimated_tokens})",
                needs_vision=needs_vision,
                estimated_tokens=estimated_tokens,
                model="ark-auto",
            )

        backend, spec = self._pick_from_eligible(eligible, estimated_tokens=estimated_tokens)
        log.info(
            "auto pool (%s/%s) → model %s on backend %s (vision=%s tokens~%d)",
            pool_protocol, self.auto_pool.strategy, spec.name, backend.name, needs_vision, estimated_tokens,
        )
        return backend, spec

    def resolve_capable(
        self,
        model_hint: str | None,
        *,
        client_protocol: str = "openai",
        needs_vision: bool,
        estimated_tokens: int,
    ) -> tuple[Backend, ModelSpec]:
        """Legacy entry: explicit if model set, else auto."""
        from router.routing_mode import is_auto_model

        if is_auto_model(model_hint):
            return self.resolve_auto(
                client_protocol=client_protocol,
                needs_vision=needs_vision,
                estimated_tokens=estimated_tokens,
            )
        return self.resolve_explicit(
            model_hint or "",
            needs_vision=needs_vision,
            estimated_tokens=estimated_tokens,
        )

    def all_models(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for b in self.backends:
            for m in b.model_specs:
                if m.name not in seen:
                    seen.add(m.name)
                    result.append(m.name)
        return result

    def all_model_metadata(self) -> list[dict[str, Any]]:
        models = [
            {
                "id": spec.name,
                "object": "model",
                "owned_by": backend.name,
                "context_window": spec.context_window,
                "vision": spec.vision,
                "routing": "explicit",
            }
            for backend, spec in self.all_specs()
        ]
        from router.routing_mode import POOL_MODEL_ID

        models.insert(0, {
            "id": POOL_MODEL_ID,
            "object": "model",
            "owned_by": "codex-switch",
            "routing": "ark-auto",
            "auto_strategy": self.auto_pool.strategy,
            "auto_pool_size": len(self.auto_pool.models) or len(self.all_specs()),
        })
        return models


_registry: BackendRegistry | None = None


def load_backends(force: bool = False) -> BackendRegistry:
    global _registry
    if _registry is not None and not force:
        return _registry
    backends, default_name, catalog, auto_pool = load_backends_file()
    _registry = BackendRegistry(backends, default_name, catalog, auto_pool)
    return _registry


def reset_registry() -> None:
    """Clear cached registry (for tests)."""
    global _registry
    _registry = None
