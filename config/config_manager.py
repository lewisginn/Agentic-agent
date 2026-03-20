"""
config_manager.py
─────────────────
Singleton YAML config manager with hot-reload and deep-merge support.
The GUI settings panel calls `cfg.set()` to write changes back to disk.
"""

from __future__ import annotations

import os
import threading
import copy
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_instance: "ConfigManager | None" = None
_lock = threading.Lock()


def get_config(path: str | Path | None = None) -> "ConfigManager":
    """Return the singleton ConfigManager, creating it if needed."""
    global _instance
    with _lock:
        if _instance is None:
            _instance = ConfigManager(path or _DEFAULT_CONFIG_PATH)
    return _instance


class ConfigManager:
    """
    Thread-safe YAML config with:
      - Dot-notation get/set   →  cfg.get("llm.model")
      - Runtime overrides      →  cfg.set("llm.temperature", 0.5)
      - Persist to disk        →  cfg.save()
      - Hot-reload             →  cfg.reload()
      - Change callbacks       →  cfg.on_change(key, callback)
    """

    def __init__(self, path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        self._path = Path(path)
        self._data: dict = {}
        self._callbacks: dict[str, list] = {}
        self._lock = threading.RLock()
        self.reload()

    # ── Load / Save ──────────────────────────────────────────

    def reload(self) -> None:
        """Re-read config from disk, merging with defaults."""
        with self._lock:
            if self._path.exists():
                with open(self._path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
            else:
                logger.warning("Config file not found: %s — using defaults.", self._path)
                loaded = {}
            self._data = loaded
            logger.debug("Config loaded from %s", self._path)

    def save(self) -> None:
        """Persist current in-memory config back to the YAML file."""
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as f:
                yaml.dump(self._data, f, default_flow_style=False, allow_unicode=True)
            logger.debug("Config saved to %s", self._path)

    # ── Dot-notation access ───────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a config value using dot-notation.
        Example: cfg.get("llm.model") → "llama3:8b"
        """
        with self._lock:
            parts = key.split(".")
            node = self._data
            for part in parts:
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return node

    def set(self, key: str, value: Any, persist: bool = True) -> None:
        """
        Set a config value using dot-notation and optionally save.
        Fires registered change callbacks.
        """
        with self._lock:
            parts = key.split(".")
            node = self._data
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            old_value = node.get(parts[-1])
            node[parts[-1]] = value
            if persist:
                self.save()

        # Fire callbacks outside the lock to avoid deadlock
        if key in self._callbacks:
            for cb in self._callbacks[key]:
                try:
                    cb(key, old_value, value)
                except Exception as exc:
                    logger.error("Config callback error: %s", exc)

    def get_section(self, section: str) -> dict:
        """Return a whole config section as a dict copy."""
        with self._lock:
            return copy.deepcopy(self._data.get(section, {}))

    # ── Change callbacks ──────────────────────────────────────

    def on_change(self, key: str, callback) -> None:
        """Register callback(key, old_val, new_val) for a dot-notation key."""
        self._callbacks.setdefault(key, []).append(callback)

    # ── Convenience properties ────────────────────────────────

    @property
    def llm(self) -> dict:
        return self.get_section("llm")

    @property
    def agent(self) -> dict:
        return self.get_section("agent")

    @property
    def rag(self) -> dict:
        return self.get_section("rag")

    @property
    def app(self) -> dict:
        return self.get_section("app")
