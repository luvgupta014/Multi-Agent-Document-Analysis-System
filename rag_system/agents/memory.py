"""
Conversation memory.

``ConversationMemory`` keeps the last ``max_turns`` user/assistant exchanges and formats
them as a plain-text prefix that can be prepended to any LLM prompt.

``SessionMemoryStore`` keeps one ``ConversationMemory`` per session ID, so users of the
API never see each other's history (problem 1). It holds at most ``max_sessions``
conversations, dropping the least recently used first, and forgets a conversation that has
been idle for ``idle_timeout_seconds``. Everything lives in this process's memory and is
lost on restart; Task 16 replaces the store with LangGraph checkpoints.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str


class ConversationMemory:
    """Rolling window conversation memory."""

    def __init__(self, max_turns: int = 5) -> None:
        self.max_turns = max_turns
        self._turns: list[Turn] = []

    def add(self, role: str, content: str) -> None:
        self._turns.append(Turn(role=role, content=content))
        # Keep only the last max_turns pairs (each pair = user + assistant)
        max_items = self.max_turns * 2
        if max_items == 0:
            self._turns.clear()
        elif len(self._turns) > max_items:
            self._turns = self._turns[-max_items:]

    def format_for_prompt(self) -> str:
        """Return memory as a text block to prepend to prompts."""
        if not self._turns:
            return ""
        lines = ["--- Conversation history ---"]
        for turn in self._turns:
            lines.append(f"{turn.role.capitalize()}: {turn.content}")
        lines.append("--- End of history ---\n")
        return "\n".join(lines)

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)


@dataclass
class _Session:
    memory: ConversationMemory
    last_used: float


class SessionMemoryStore:
    """One ``ConversationMemory`` per session ID, capped in number and expiring when idle.

    Safe to use from several threads. Sessions are kept in least-recently-used order, so
    both expiry and eviction only ever look at the oldest entries.
    """

    def __init__(
        self,
        max_turns: int = 5,
        max_sessions: int = 500,
        idle_timeout_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_turns < 0:
            raise ValueError("max_turns must be 0 or more")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        if idle_timeout_seconds <= 0:
            raise ValueError("idle_timeout_seconds must be positive")
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self.idle_timeout_seconds = idle_timeout_seconds
        self._clock = clock
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> ConversationMemory:
        """The memory of ``session_id``, created empty if the session is new or expired."""
        with self._lock:
            now = self._clock()
            self._drop_idle(now)
            session = self._sessions.get(session_id)
            if session is None:
                while len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                session = _Session(ConversationMemory(max_turns=self.max_turns), now)
                self._sessions[session_id] = session
            else:
                session.last_used = now
                self._sessions.move_to_end(session_id)
            return session.memory

    def drop(self, session_id: str) -> bool:
        """Forget a session. Returns False if it wasn't there."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _drop_idle(self, now: float) -> None:
        while self._sessions:
            oldest = next(iter(self._sessions.values()))
            if now - oldest.last_used < self.idle_timeout_seconds:
                return
            self._sessions.popitem(last=False)

    def __contains__(self, session_id: object) -> bool:
        with self._lock:
            self._drop_idle(self._clock())
            return session_id in self._sessions

    def __len__(self) -> int:
        with self._lock:
            self._drop_idle(self._clock())
            return len(self._sessions)
