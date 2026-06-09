from abc import ABC, abstractmethod


class ProviderProfile(ABC):
  name: str = "generic"

  @abstractmethod
  def resolve_model(self, body: dict, default_model: str, reasoning_model: str) -> str:
    ...

  def adapt_payload(self, payload: dict, body: dict) -> dict:
    return payload

  def chat_completions_path(self) -> str:
    return "/chat/completions"

  def flatten_messages(self, messages: list[dict]) -> list[dict]:
    return messages
