"""
sidebar_pulse.py
────────────────
Persistent Sidebar Pulse Strip for LocalAgent.

A slim three-cell status bar that sits pinned inside the sidebar
(above the Settings button) and shows the current system health at a
glance without requiring any panel to be opened.

Cells
─────
  [●  Agent]       — IDLE (grey) / ACTIVE (green) / ERROR (red)
  [📦  N examples] — count from collected.jsonl; amber if < 10, green otherwise
  [🏋  Fine-tune]  — NOT STARTED (red) / IN PROGRESS (amber) / DONE (green)

Auto-refreshes every 10 seconds by re-reading collected.jsonl and
trainer_state.json from disk.  Also updated synchronously via
update_state() when the agent loop reports a status change.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import customtkinter as ctk
from gui.assets.styles import FONTS

ROOT           = Path(__file__).resolve().parent.parent.parent
COLLECTED      = ROOT / "training" / "data" / "collected.jsonl"
TRAINER_STATE  = ROOT / "training" / "output" / "lora_adapter" / "trainer_state.json"

_GREEN  = "#4caf50"
_AMBER  = "#ff9800"
_RED    = "#f44336"
_MUTED  = "#666666"
_BG     = "#181818"
_BORDER = "#2a2a2a"


def _count_examples(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    except Exception:
        return 0


def _finetune_phase() -> tuple[str, str]:
    """
    Returns (label, colour) for the fine-tune cell.
      DONE         — trainer_state.json exists with best_model_checkpoint
      IN PROGRESS  — trainer_state.json exists but no best_model_checkpoint
      NOT STARTED  — trainer_state.json missing
    """
    if not TRAINER_STATE.exists():
        return "NOT STARTED", _RED
    try:
        state = json.loads(TRAINER_STATE.read_text())
        if state.get("best_model_checkpoint"):
            return "DONE ✅", _GREEN
        return "IN PROGRESS", _AMBER
    except Exception:
        return "UNKNOWN", _MUTED


class SidebarPulse(ctk.CTkFrame):
    """
    A slim three-cell status strip.

    Parameters
    ----------
    parent   : parent widget (the sidebar frame)
    theme    : theme dict from styles.py
    """

    REFRESH_MS = 10_000   # 10 seconds

    def __init__(self, parent, theme: dict, **kwargs):
        super().__init__(
            parent,
            fg_color=_BG,
            corner_radius=8,
            border_width=1,
            border_color=_BORDER,
            height=38,
            **kwargs,
        )
        self._theme         = theme
        self._agent_state   = "IDLE"
        self._agent_colour  = _MUTED
        self._after_id: str | None = None

        self.grid_columnconfigure((0, 1, 2), weight=1)
        self._build_cells()
        self._schedule_refresh()

    # ── Build ──────────────────────────────────────────────────────────

    def _build_cells(self) -> None:
        fam  = FONTS["family"]
        size = FONTS.get("size_xs", 10)

        # Cell 0 — Agent state
        self._agent_dot = ctk.CTkLabel(
            self, text="●", font=(fam, size + 2), text_color=_MUTED, width=8, anchor="e"
        )
        self._agent_dot.grid(row=0, column=0, padx=(6, 2), pady=4, sticky="e")

        self._agent_lbl = ctk.CTkLabel(
            self, text="IDLE", font=(fam, size, "bold"), text_color=_MUTED, anchor="w"
        )
        self._agent_lbl.grid(row=0, column=0, padx=(18, 0), pady=4, sticky="w")

        # Cell 1 — Example count
        self._ex_lbl = ctk.CTkLabel(
            self, text="📦 0 ex", font=(fam, size), text_color=_RED, anchor="center"
        )
        self._ex_lbl.grid(row=0, column=1, padx=4, pady=4, sticky="ew")

        # Cell 2 — Fine-tune phase
        self._ft_lbl = ctk.CTkLabel(
            self, text="🏋 NOT STARTED", font=(fam, size), text_color=_RED, anchor="center"
        )
        self._ft_lbl.grid(row=0, column=2, padx=(4, 6), pady=4, sticky="ew")

    # ── Refresh logic ──────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Re-read files in a background thread, then update labels on main thread."""
        def _worker():
            ex_count            = _count_examples(COLLECTED)
            ft_label, ft_colour = _finetune_phase()
            self.after(0, lambda: self._apply(ex_count, ft_label, ft_colour))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply(self, ex_count: int, ft_label: str, ft_colour: str) -> None:
        ex_colour = _GREEN if ex_count >= 10 else (_AMBER if ex_count > 0 else _RED)
        self._ex_lbl.configure(text=f"📦 {ex_count} ex", text_color=ex_colour)
        self._ft_lbl.configure(text=f"🏋 {ft_label}", text_color=ft_colour)

    def _schedule_refresh(self) -> None:
        self._refresh()
        self._after_id = self.after(self.REFRESH_MS, self._schedule_refresh)

    # ── Public API ─────────────────────────────────────────────────────

    def update_state(self, state: str) -> None:
        """
        Called by main_window when the agent loop posts a status change.

        Parameters
        ----------
        state : "IDLE" | "ACTIVE" | "ERROR"
        """
        colours = {"IDLE": _MUTED, "ACTIVE": _GREEN, "ERROR": _RED}
        colour  = colours.get(state.upper(), _MUTED)
        self._agent_state  = state.upper()
        self._agent_colour = colour
        self._agent_dot.configure(text_color=colour)
        self._agent_lbl.configure(text=state.upper(), text_color=colour)

    def destroy(self) -> None:
        if self._after_id:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
        super().destroy()
