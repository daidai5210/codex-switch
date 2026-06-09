from urllib.parse import urlparse

from providers.base import ProviderProfile
from providers.deepseek import DeepSeekProfile
from providers.glm import GlmProfile
from providers.generic import GenericProfile
from providers.minimax import MiniMaxProfile
from providers.moonshot import MoonshotProfile
from providers.qwen import QwenProfile
from providers.siliconflow import SiliconFlowProfile

_PROFILES: dict[str, type[ProviderProfile]] = {
    "deepseek": DeepSeekProfile,
    "moonshot": MoonshotProfile,
    "glm": GlmProfile,
    "qwen": QwenProfile,
    "minimax": MiniMaxProfile,
    "siliconflow": SiliconFlowProfile,
    "generic": GenericProfile,
}

_HOST_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("deepseek",), "deepseek"),
    (("moonshot", "kimi"), "moonshot"),
    (("bigmodel", "glm", "zhipu"), "glm"),
    (("dashscope", "aliyuncs"), "qwen"),
    (("minimax",), "minimax"),
    (("siliconflow",), "siliconflow"),
]


def detect_provider(base_url: str) -> str:
    host = (urlparse(base_url).hostname or "").lower()
    for hints, name in _HOST_HINTS:
        if any(h in host for h in hints):
            return name
    return "generic"


def get_provider_profile(base_url: str) -> ProviderProfile:
    name = detect_provider(base_url)
    return _PROFILES[name]()
