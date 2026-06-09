import logging

from config import OPENAI_NATIVE_PREFIXES
from convert.utils import extract_text
from providers.base import ProviderProfile

log = logging.getLogger("codex-switch")


class QwenProfile(ProviderProfile):
    name = "qwen"

    def resolve_model(self, body: dict, default_model: str, reasoning_model: str) -> str:
        model = body.get("model", default_model)
        if any(model.startswith(p) for p in OPENAI_NATIVE_PREFIXES):
            model = default_model
        return model

    def flatten_messages(self, messages: list[dict]) -> list[dict]:
        flattened = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                flat = dict(msg)
                flat["content"] = extract_text(content)
                flattened.append(flat)
            else:
                flattened.append(msg)
        return flattened

    def adapt_payload(self, payload: dict, body: dict) -> dict:
        payload["messages"] = self.flatten_messages(payload.get("messages", []))
        reasoning = body.get("reasoning") or {}
        effort = reasoning.get("effort", "") if isinstance(reasoning, dict) else ""
        if effort:
            payload["enable_thinking"] = True
            log.info("Qwen: reasoning.effort=%s → enable_thinking=true", effort)
        return payload
