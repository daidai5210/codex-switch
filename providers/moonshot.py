import logging

from config import OPENAI_NATIVE_PREFIXES
from providers.base import ProviderProfile

log = logging.getLogger("codex-switch")


class MoonshotProfile(ProviderProfile):
    name = "moonshot"

    def resolve_model(self, body: dict, default_model: str, reasoning_model: str) -> str:
        model = body.get("model", default_model)
        if any(model.startswith(p) for p in OPENAI_NATIVE_PREFIXES):
            model = default_model
        return model

    def adapt_payload(self, payload: dict, body: dict) -> dict:
        if "max_tokens" in payload:
            payload["max_completion_tokens"] = payload.pop("max_tokens")

        if payload.get("tool_choice") not in (None, "auto", "none"):
            log.info("Moonshot: downgrading tool_choice to auto")
            payload["tool_choice"] = "auto"
        return payload
