import os

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
BASE_URL = os.getenv("BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "deepseek-chat")
REASONING_MODEL = os.getenv("REASONING_MODEL", "deepseek-reasoner")
PORT = int(os.getenv("PORT", "8080"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
CONVERSATION_TTL_SECONDS = int(os.getenv("CONVERSATION_TTL_SECONDS", "7200"))
CONVERSATION_MAX_ENTRIES = int(os.getenv("CONVERSATION_MAX_ENTRIES", "500"))

UPSTREAM_PROTOCOL = os.getenv("UPSTREAM_PROTOCOL", "openai").lower()
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", API_KEY)
ANTHROPIC_VERSION = os.getenv("ANTHROPIC_VERSION", "2023-06-01")

PROXY_API_KEY = os.getenv("PROXY_API_KEY", "")
UPSTREAM_MAX_RETRIES = int(os.getenv("UPSTREAM_MAX_RETRIES", "2"))
BACKENDS_FILE = os.getenv("BACKENDS_FILE", "backends.yaml")

OPENAI_NATIVE_PREFIXES = (
    "gpt-",
    "o1",
    "o3",
    "o4",
    "codex-",
    "text-",
    "dall-e",
    "tts-",
    "whisper-",
)
