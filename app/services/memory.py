"""Per-session conversation memory.

In-process, thread-safe, bounded ring buffer. Swap for Redis behind the same
interface if multi-instance deployment is needed.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    content: str


class ConversationMemory:
    """Stores the last N turns per session id."""

    def __init__(self, max_turns: int = 6):
        # max_turns counts user+assistant messages combined; we double it so the
        # number of *pairs* roughly matches the configured value.
        self._capacity = max_turns * 2
        self._sessions: dict[str, deque[Turn]] = {}
        self._lock = threading.Lock()

    def new_session(self) -> str:
        return uuid.uuid4().hex

    def get(self, session_id: str) -> list[Turn]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def append(self, session_id: str, role: str, content: str) -> None:
        if not content:
            return
        with self._lock:
            buf = self._sessions.get(session_id)
            if buf is None:
                buf = deque(maxlen=self._capacity)
                self._sessions[session_id] = buf
            buf.append(Turn(role=role, content=content))

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def as_prompt(self, session_id: str) -> str:
        """Render recent turns as an LLM-friendly transcript."""
        turns = self.get(session_id)
        if not turns:
            return ""
        lines = []
        for t in turns:
            who = "User" if t.role == "user" else "Assistant"
            lines.append(f"{who}: {t.content}")
        return "\n".join(lines)
