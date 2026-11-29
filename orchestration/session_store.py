"""Isolated per-passenger session store with TTL expiration."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PassengerSession:
    """Isolated conversation and railway context for a single kiosk passenger."""

    session_id: str
    origin_station: str = "CBE"
    language_code: str | None = None
    destination_station: str | None = None
    conversation_stage: str = "greeting"
    candidate_stations: list[dict[str, Any]] = field(default_factory=list)
    candidate_trains: list[dict[str, Any]] = field(default_factory=list)
    nearby_trains: list[dict[str, Any]] = field(default_factory=list)
    selected_train: dict[str, Any] | None = None
    pending_clarification: str | None = None
    last_tool_results: dict[str, Any] = field(default_factory=dict)
    last_question: str | None = None
    last_opening_phrase: str | None = None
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
    """Thread-safe session store with TTL expiration and optional JSON persistence."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 180,
        default_origin: str = "CBE",
        persist_path: str | Path | None = None,
    ) -> None:
        self._ttl_seconds = max(60, ttl_seconds)
        self._default_origin = default_origin
        self._persist_path = Path(persist_path) if persist_path else None
        self._sessions: dict[str, PassengerSession] = {}
        self._lock = threading.Lock()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._persist_path or not self._persist_path.is_file():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            now = time.monotonic()
            for sid, item in raw.items():
                if not isinstance(item, dict):
                    continue
                saved_wall = float(item.get("_wall_updated_at") or 0.0)
                if saved_wall and (time.time() - saved_wall) > self._ttl_seconds:
                    continue
                data = {k: v for k, v in item.items() if not k.startswith("_")}
                data["updated_at"] = now
                self._sessions[sid] = PassengerSession(**data)
        except (OSError, ValueError, TypeError):
            pass

    def save(self) -> None:
        if not self._persist_path:
            return
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        if not self._persist_path:
            return
        try:
            wall_now = time.time()
            mono_now = time.monotonic()
            payload = {}
            for sid, sess in self._sessions.items():
                d = asdict(sess)
                d["_wall_updated_at"] = wall_now - max(0.0, mono_now - sess.updated_at)
                payload[sid] = d
            self._persist_path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            pass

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
            self._save_locked()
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
            self._save_locked()
            return session
