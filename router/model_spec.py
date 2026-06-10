"""Per-model capability metadata (context window, vision)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_CONTEXT_WINDOW = 128_000
# Keep headroom so token heuristics do not land on models near their real API limit.
CONTEXT_HEADROOM_RATIO = 0.88


@dataclass
class ModelSpec:
    name: str
    context_window: int = DEFAULT_CONTEXT_WINDOW
    vision: bool = False
    backend_name: str = ""

    def fits(self, *, needs_vision: bool, estimated_tokens: int) -> bool:
        if needs_vision and not self.vision:
            return False
        if self.context_window > 0:
            limit = int(self.context_window * CONTEXT_HEADROOM_RATIO)
            if estimated_tokens > limit:
                return False
        return True


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes", "on")
    if value is None:
        return default
    return bool(value)


def parse_model_entry(
    entry: Any,
    *,
    catalog: dict[str, dict[str, Any]] | None = None,
    backend_name: str = "",
) -> ModelSpec | None:
    """Parse a model entry from backends.yaml (string or object)."""
    catalog = catalog or {}

    if isinstance(entry, str):
        name = entry.strip()
        if not name:
            return None
        meta = catalog.get(name, {})
        return ModelSpec(
            name=name,
            context_window=int(meta.get("context_window", DEFAULT_CONTEXT_WINDOW) or DEFAULT_CONTEXT_WINDOW),
            vision=_coerce_bool(meta.get("vision"), False),
            backend_name=backend_name,
        )

    if isinstance(entry, dict):
        name = entry.get("name") or entry.get("id") or entry.get("model")
        if not name:
            return None
        name = str(name)
        meta = catalog.get(name, {})
        cw = entry.get("context_window", meta.get("context_window", DEFAULT_CONTEXT_WINDOW))
        vision = entry.get("vision", meta.get("vision", False))
        return ModelSpec(
            name=name,
            context_window=int(cw or DEFAULT_CONTEXT_WINDOW),
            vision=_coerce_bool(vision, False),
            backend_name=backend_name,
        )

    return None


def parse_models_catalog(raw: Any) -> dict[str, dict[str, Any]]:
    """Parse top-level models_catalog / model_catalog section."""
    if not isinstance(raw, dict):
        return {}
    catalog: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            catalog[str(key)] = value
    return catalog
