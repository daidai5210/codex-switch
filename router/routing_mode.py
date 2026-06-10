"""Routing mode: explicit model name vs ark-auto pool."""

from __future__ import annotations

# Virtual model id exposed to clients (Codex / Claude Code config)
POOL_MODEL_ID = "ark-auto"

# Aliases that trigger account-pool load balancing (plain "auto" intentionally excluded)
ARK_AUTO_MODEL_NAMES = frozenset({
    POOL_MODEL_ID,
    "ark_auto",
    "router/ark-auto",
    "codex-switch/ark-auto",
})


def is_auto_model(model: str | None) -> bool:
    """True when client requests ark-auto pool routing."""
    if not model:
        return False
    return model.strip().lower() in ARK_AUTO_MODEL_NAMES


def is_explicit_model(model: str | None) -> bool:
    return not is_auto_model(model)


def should_use_ark_auto_pool(model: str | None, *, model_registered: bool) -> bool:
    """Use ark-auto pool when client asks for ark-auto or an unconfigured model name."""
    if is_auto_model(model):
        return True
    if not (model or "").strip():
        return True
    return not model_registered


def pool_protocol_for_client(client_protocol: str) -> str:
    """Map client protocol to ark-auto pool filter (openai | anthropic).

    responses and chat both convert to OpenAI Chat Completions upstream;
    anthropic clients use the Anthropic Messages pool.
    """
    if client_protocol == "anthropic":
        return "anthropic"
    return "openai"
