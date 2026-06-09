"""Backend registry and model→backend mapping."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config

log = logging.getLogger("codex-switch")

VALID_PROTOCOLS = frozenset({"openai", "anthropic"})
VALID_STRATEGIES = frozenset({"round_robin", "random", "failover", "least_busy"})


@dataclass
class Backend:
    name: str
    url: str
    protocol: str
    models: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    strategy: str = "round_robin"
    max_concurrency: int = 0
    weight: int = 1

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


def _parse_backend(raw: dict[str, Any]) -> Backend | None:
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
    models = [m for m in (raw.get("models") or []) if m]

    return Backend(
        name=str(name),
        url=str(url).rstrip("/"),
        protocol=protocol,
        models=models,
        keys=keys,
        strategy=strategy,
        max_concurrency=int(raw.get("max_concurrency", 0) or 0),
        weight=int(raw.get("weight", 1) or 1),
    )


def _env_fallback_backend() -> Backend:
    if config.UPSTREAM_PROTOCOL == "anthropic":
        return Backend(
            name="env-default",
            url=config.ANTHROPIC_BASE_URL.rstrip("/"),
            protocol="anthropic",
            models=[config.DEFAULT_MODEL, config.REASONING_MODEL],
            keys=[config.ANTHROPIC_API_KEY] if config.ANTHROPIC_API_KEY else [],
            strategy="failover",
            max_concurrency=0,
        )
    return Backend(
        name="env-default",
        url=config.BASE_URL.rstrip("/"),
        protocol="openai",
        models=[config.DEFAULT_MODEL, config.REASONING_MODEL],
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


def load_backends_file(path: str | Path | None = None) -> tuple[list[Backend], str | None]:
    """Load backends from yaml/json; return (backends, default_backend_name)."""
    file_path = Path(path or config.BACKENDS_FILE)
    if not file_path.is_file():
        log.info("no backends file at %s, using .env fallback", file_path)
        return [_env_fallback_backend()], None

    if file_path.suffix.lower() in (".json",):
        data = _load_json(file_path)
    else:
        data = _load_yaml(file_path)

    raw_list = data.get("backends") or []
    backends: list[Backend] = []
    for raw in raw_list:
        if isinstance(raw, dict):
            b = _parse_backend(raw)
            if b and b.keys:
                backends.append(b)
            elif b:
                log.warning("backend %s has no keys, skipped", b.name)

    if not backends:
        log.warning("backends file empty or invalid, using .env fallback")
        return [_env_fallback_backend()], None

    default_name = data.get("default_backend")
    log.info("loaded %d backend(s) from %s", len(backends), file_path)
    return backends, str(default_name) if default_name else None


class BackendRegistry:
    """Maps models to backends and resolves default."""

    def __init__(self, backends: list[Backend], default_name: str | None = None):
        self.backends = backends
        self._by_name = {b.name: b for b in backends}
        self._model_map: dict[str, Backend] = {}
        for b in backends:
            for m in b.models:
                self._model_map[m] = b
        if default_name and default_name in self._by_name:
            self.default = self._by_name[default_name]
        else:
            self.default = backends[0]

    def resolve(self, model: str | None) -> Backend:
        if model and model in self._model_map:
            return self._model_map[model]
        if model:
            for b in self.backends:
                if model in b.models:
                    return b
        return self.default

    def all_models(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for b in self.backends:
            for m in b.models:
                if m not in seen:
                    seen.add(m)
                    result.append(m)
        return result


_registry: BackendRegistry | None = None


def load_backends(force: bool = False) -> BackendRegistry:
    global _registry
    if _registry is not None and not force:
        return _registry
    backends, default_name = load_backends_file()
    _registry = BackendRegistry(backends, default_name)
    return _registry


def reset_registry() -> None:
    """Clear cached registry (for tests)."""
    global _registry
    _registry = None
