import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from config import CONVERSATION_MAX_ENTRIES, CONVERSATION_TTL_SECONDS

log = logging.getLogger("codex-switch")


@dataclass
class ConversationEntry:
    messages: list[dict]
    parent_id: str | None = None
    created_at: float = field(default_factory=time.time)


class ConversationStore:
    """In-memory LRU store mapping response_id to chat message history."""

    def __init__(self, max_entries: int = CONVERSATION_MAX_ENTRIES, ttl_seconds: int = CONVERSATION_TTL_SECONDS):
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, ConversationEntry] = OrderedDict()

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [rid for rid, entry in self._entries.items() if now - entry.created_at > self._ttl_seconds]
        for rid in expired:
            del self._entries[rid]
            log.debug("expired conversation %s", rid)

    def _touch(self, response_id: str) -> ConversationEntry | None:
        self._purge_expired()
        entry = self._entries.get(response_id)
        if entry is None:
            return None
        self._entries.move_to_end(response_id)
        return entry

    def get_messages(self, response_id: str) -> list[dict] | None:
        entry = self._touch(response_id)
        if entry is None:
            return None
        return list(entry.messages)

    def save(self, response_id: str, messages: list[dict], parent_id: str | None = None) -> None:
        self._purge_expired()
        self._entries[response_id] = ConversationEntry(
            messages=list(messages),
            parent_id=parent_id,
        )
        self._entries.move_to_end(response_id)
        while len(self._entries) > self._max_entries:
            evicted, _ = self._entries.popitem(last=False)
            log.debug("evicted conversation %s (LRU)", evicted)

    @property
    def size(self) -> int:
        self._purge_expired()
        return len(self._entries)

    def should_store(self, body: dict) -> bool:
        return body.get("store", True) is not False

    def resolve_base_messages(self, body: dict) -> list[dict]:
        """Return prior history from previous_response_id, or empty list."""
        if not self.should_store(body):
            return []

        prev_id = body.get("previous_response_id")
        if not prev_id:
            return []

        history = self.get_messages(prev_id)
        if history is None:
            log.warning("previous_response_id %s not found in store", prev_id)
            return []
        return list(history)


conversation_store = ConversationStore()
