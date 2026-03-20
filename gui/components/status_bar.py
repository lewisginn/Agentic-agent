"""
status_bar.py
─────────────
Animated status bar widget that shows the current agent state.
Includes a pulsing dot, status text, and token count.
"""

from __future__ import annotations

import time
import threading
import customtkinter as ctk

from gui.assets.styles import FONTS, LAYOUT

# Maps status keys → palette key names (all hex values live in styles.py DARK/LIGHT)
_STATUS_PALETTE_KEY: dict[str, str] = {
    "idle":      "status_idle",
    "thinking":  "status_thinking",
    "tool":      "status_tool",
    "done":      "status_done",
    "error":     "status_error",
    "searching": "status_searching",
    "loading":   "status_loading",
}


def _status_to_key(text: str) -> str:
    t = text.lower()
    if "think" in t: return "thinking"
    if "tool" in t or "execut" in t or "call" in t: return "tool"
    if "search" in t: return "searching"
    if "load" in t or "embed" in t or "index" in t: return "loading"
    if "error" in t or "fail" in t: return "error"
    if "done" in t or "complet" in t or "ready" in t: return "done"
    return "idle"


class StatusBar(ctk.CTkFrame):
    """
    A slim status bar with:
      • Animated pulsing color dot
      • Status message text
      • Token counter (optional)
      • Model name badge
    """

    def __init__(self, parent, theme: dict, **kwargs):
        super().__init__(
            parent,
            height=LAYOUT["status_bar_height"],
            fg_color=theme.get("bg_header", "#0d0d0d"),
            corner_radius=0,
            **kwargs,
        )
        self._theme        = theme
        self._pulse_job    = None
        self._pulse_on     = False
        self._pulse_bright = True   # tracks pulse phase; avoids fragile color comparison
        self._token_count  = 0
        self._build_ui()

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)

        # ── Pulsing dot ────────────────────────────────────────
        self._dot = ctk.CTkLabel(
            self,
            text="●",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("status_idle", "#555555"),
            width=20,
        )
        self._dot.grid(row=0, column=0, padx=(10, 4), pady=4, sticky="w")

        # ── Status text ────────────────────────────────────────
        self._label = ctk.CTkLabel(
            self,
            text="Ready",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_secondary", "#888888"),
            anchor="w",
        )
        self._label.grid(row=0, column=1, padx=0, pady=4, sticky="w")

        # ── Token counter ──────────────────────────────────────
        self._token_label = ctk.CTkLabel(
            self,
            text="",
            font=(FONTS["family_mono"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._token_label.grid(row=0, column=2, padx=(0, 8), pady=4, sticky="e")

        # ── Model badge ────────────────────────────────────────
        self._model_badge = ctk.CTkLabel(
            self,
            text="● offline",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("status_idle", "#555555"),
        )
        self._model_badge.grid(row=0, column=3, padx=(0, 12), pady=4, sticky="e")

    def set_status(self, text: str) -> None:
        """Update the status text and dot color. Thread-safe."""
        def _update():
            key         = _status_to_key(text)
            palette_key = _STATUS_PALETTE_KEY.get(key, "status_idle")
            color       = self._theme.get(palette_key, self._theme.get("status_idle", "#555555"))
            self._label.configure(text=text)
            self._dot.configure(text_color=color)
            if key in ("thinking", "tool", "searching", "loading"):
                self._start_pulse(color)
            else:
                self._stop_pulse()
                self._dot.configure(text_color=color)

        self.after(0, _update)

    def set_model(self, model: str, connected: bool = True) -> None:
        """Update the model name badge."""
        color = self._theme.get("status_done" if connected else "status_idle", "#555555")
        badge = f"● {model}" if connected else f"○ {model}"
        self.after(0, lambda: self._model_badge.configure(text=badge, text_color=color))

    def add_tokens(self, n: int) -> None:
        self._token_count += n
        txt = f"{self._token_count:,} tok"
        self.after(0, lambda: self._token_label.configure(text=txt))

    def reset_tokens(self) -> None:
        self._token_count = 0
        self.after(0, lambda: self._token_label.configure(text=""))

    # ── Pulse animation ────────────────────────────────────────

    def _start_pulse(self, color: str) -> None:
        self._pulse_color = color
        if not self._pulse_on:
            self._pulse_on     = True
            self._pulse_bright = True
            self._pulse()

    def _stop_pulse(self) -> None:
        self._pulse_on = False
        if self._pulse_job:
            self.after_cancel(self._pulse_job)
            self._pulse_job = None

    def _pulse(self) -> None:
        if not self._pulse_on:
            return
        # Toggle between the active color and dimmed color using a boolean state flag
        self._pulse_bright = not self._pulse_bright
        next_color = self._pulse_color if self._pulse_bright else self._theme.get("status_idle", "#555555")
        self._dot.configure(text_color=next_color)
        self._pulse_job = self.after(600, self._pulse)
