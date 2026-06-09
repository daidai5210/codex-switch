from config import OPENAI_NATIVE_PREFIXES
from providers.base import ProviderProfile


class GenericProfile(ProviderProfile):
    name = "generic"

    def resolve_model(self, body: dict, default_model: str, reasoning_model: str) -> str:
        model = body.get("model", default_model)
        if any(model.startswith(p) for p in OPENAI_NATIVE_PREFIXES):
            model = default_model
        return model
