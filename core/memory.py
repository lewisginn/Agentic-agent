"""
memory.py
─────────
Manages the agent's short-term conversation history and
long-term persistent memory (stored as JSON on disk).

Features:
  • Sliding window context (trimmed by token count or message count)
  • Named conversation sessions with save/load
  • Quick search over past sessions
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from config import get_config

logger = logging.getLogger(__name__)

_SESSIONS_DIR = Path("./data/sessions")


class ConversationMemory:
    """
    Short-term memory: stores the current chat as a list of messages
    and enforces the configured sliding window.
    """

    def __init__(self, session_id: str | None = None) -> None:
        self._cfg = get_config()
        self.session_id: str = session_id or f"session_{int(time.time())}"
        self.messages: list[dict] = []           # {"role": ..., "content": ...}
        self._window: int = self._cfg.get("agent.memory_window", 20)

    # ── CRUD ──────────────────────────────────────────────────

    def add(self, role: str, content: str) -> None:
        """Append a message and trim if over the window limit."""
        self.messages.append({"role": role, "content": content})
        self._trim()

    def get_history(self, n: int | None = None) -> list[dict]:
        """Return recent messages, excluding the system message."""
        msgs = [m for m in self.messages if m["role"] != "system"]
        if n:
            return msgs[-n:]
        return msgs

    def clear(self) -> None:
        self.messages = []

    def _trim(self) -> None:
        """Keep only the most recent `_window` non-system messages."""
        non_sys = [m for m in self.messages if m["role"] != "system"]
        sys_msgs = [m for m in self.messages if m["role"] == "system"]
        if len(non_sys) > self._window:
            non_sys = non_sys[-self._window:]
        self.messages = sys_msgs + non_sys

    # ── Persistence ───────────────────────────────────────────

    def save(self, title: str | None = None) -> Path:
        """Serialize this session to disk. Returns the saved path."""
        _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        data = {
            "id":        self.session_id,
            "title":     title or self._auto_title(),
            "timestamp": time.time(),
            "messages":  self.messages,
        }
        path = _SESSIONS_DIR / f"{self.session_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Session saved: %s", path)
        return path

    @classmethod
    def load(cls, session_id: str) -> "ConversationMemory":
        path = _SESSIONS_DIR / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        mem = cls(session_id=data["id"])
        mem.messages = data.get("messages", [])
        return mem

    @classmethod
    def list_sessions(cls) -> list[dict]:
        """Return all saved sessions sorted newest-first."""
        _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        sessions = []
        for path in sorted(_SESSIONS_DIR.glob("*.json"), reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sessions.append({
                    "id":        data.get("id", path.stem),
                    "title":     data.get("title", path.stem),
                    "timestamp": data.get("timestamp", 0),
                    "path":      str(path),
                })
            except Exception:
                pass
        return sessions

    @classmethod
    def delete_session(cls, session_id: str) -> bool:
        path = _SESSIONS_DIR / f"{session_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def _auto_title(self) -> str:
        """Generate a short title from the first user message."""
        for msg in self.messages:
            if msg["role"] == "user":
                text = msg["content"][:60].strip()
                return text + ("…" if len(msg["content"]) > 60 else "")
        return f"Chat {self.session_id}"

    def __len__(self) -> int:
        return len(self.messages)
