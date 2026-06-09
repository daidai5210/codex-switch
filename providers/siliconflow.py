from config import OPENAI_NATIVE_PREFIXES
from providers.base import ProviderProfile


class SiliconFlowProfile(ProviderProfile):
    name = "siliconflow"

    def resolve_model(self, body: dict, default_model: str, reasoning_model: str) -> str:
        model = body.get("model", default_model)
        if any(model.startswith(p) for p in OPENAI_NATIVE_PREFIXES):
            model = default_model

        reasoning = body.get("reasoning") or {}
        effort = reasoning.get("effort", "") if isinstance(reasoning, dict) else ""
        if effort and reasoning_model and model != reasoning_model:
            model = reasoning_model
        return model
