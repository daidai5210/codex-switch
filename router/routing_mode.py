"""Routing mode: explicit model name vs auto pool."""

from __future__ import annotations

AUTO_MODEL_NAMES = frozenset({
    "auto",
    "router/auto",
    "codex-switch/auto",
})


def is_auto_model(model: str | None) -> bool:
    if not model:
        return True
    return model.strip().lower() in AUTO_MODEL_NAMES


def is_explicit_model(model: str | None) -> bool:
    return not is_auto_model(model)
