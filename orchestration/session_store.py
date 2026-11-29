"""Isolated per-passenger session store with TTL expiration."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PassengerSession:
    """Isolated conversation and railway context for a single kiosk passenger."""

    session_id: str
    origin_station: str = "CBE"
    language_code: str | None = None
    destination_station: str | None = None
    conversation_stage: str = "greeting"
    candidate_trains: list[dict[str, Any]] = field(default_factory=list)
    selected_train: dict[str, Any] | None = None
    pending_clarification: str | None = None
    last_tool_results: dict[str, Any] = field(default_factory=dict)
    last_question: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.updated_at = time.monotonic()

    def append_message(self, role: str, content: str, *, max_history: int = 20) -> None:
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > max_history:
            self.messages = self.messages[-max_history:]
        self.touch()


class SessionStore:
    """Thread-safe in-memory session store with strict cross-session isolation."""

    def __init__(self, *, ttl_seconds: int = 1800, default_origin: str = "CBE") -> None:
        self._ttl_seconds = max(60, ttl_seconds)
        self._default_origin = default_origin
        self._sessions: dict[str, PassengerSession] = {}
        self._lock = threading.Lock()

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if (now - sess.updated_at) > self._ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_or_create(self, session_id: str | None = None) -> PassengerSession:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(sid)
            if session is None:
                session = PassengerSession(
                    session_id=sid,
                    origin_station=self._default_origin,
                    updated_at=now,
                )
                self._sessions[sid] = session
            else:
                session.touch()
            return session

    def get(self, session_id: str) -> PassengerSession | None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(session_id)
            if session is not None:
                session.touch()
            return session

    def reset(self, session_id: str) -> PassengerSession:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            session = PassengerSession(
                session_id=session_id,
                origin_station=self._default_origin,
                updated_at=now,
            )
            self._sessions[session_id] = session
            return session
