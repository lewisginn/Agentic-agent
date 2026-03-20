"""
plan_view.py
────────────
Displays the autonomous agent's task plan as a live step-by-step progress panel.

Shows above the chat area when autonomous mode is active.
Each step has a status dot: ○ pending → ◎ running → ● done / ✗ failed.
"""

from __future__ import annotations

import customtkinter as ctk
from gui.assets.styles import FONTS


# Status dot + colors (resolved from theme at runtime)
_STATUS_META = {
    "pending": ("○", "text_muted"),
    "running": ("◎", "accent"),
    "done":    ("●", "success"),
    "failed":  ("✗", "danger"),
}


class PlanView(ctk.CTkFrame):
    """
    Compact plan panel that shows numbered task steps with live status.

    Usage:
        plan_view = PlanView(parent, theme=theme)
        plan_view.set_plan([
            {"id": 1, "task": "Search for Python frameworks", "status": "pending"},
            {"id": 2, "task": "Write comparison document",    "status": "pending"},
        ])
        plan_view.update_step(1, "running")
        plan_view.update_step(1, "done")
        plan_view.update_step(2, "running")
    """

    def __init__(self, parent, theme: dict, **kwargs):
        super().__init__(
            parent,
            fg_color=theme.get("bg_sidebar", "#141414"),
            corner_radius=8,
            **kwargs,
        )
        self._theme     = theme
        self._rows: dict[int, dict] = {}   # step_id → {"dot": Label, "lbl": Label}
        self._build_header()

    def _build_header(self):
        self.grid_columnconfigure(0, weight=1)
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))

        ctk.CTkLabel(
            hdr,
            text="⚡  Autonomous Task Plan",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
            anchor="w",
        ).pack(side="left")

        self._status_lbl = ctk.CTkLabel(
            hdr,
            text="",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="e",
        )
        self._status_lbl.pack(side="right")

    def set_plan(self, steps: list[dict]) -> None:
        """
        Populate the plan view with steps.
        steps: [{"id": int, "task": str, "status": "pending"|...}, ...]
        Called from the main thread via .after(0, ...).
        """
        # Clear existing step rows
        for widget in self.grid_slaves():
            if hasattr(widget, "_plan_row"):
                widget.destroy()
        self._rows.clear()

        for i, step in enumerate(steps):
            row = ctk.CTkFrame(self, fg_color="transparent")
            row._plan_row = True   # type: ignore[attr-defined]
            row.grid(row=i + 1, column=0, sticky="ew", padx=10, pady=2)
            row.grid_columnconfigure(1, weight=1)

            dot = ctk.CTkLabel(
                row,
                text="○",
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_muted", "#555555"),
                width=22,
            )
            dot.grid(row=0, column=0, padx=(0, 6))

            lbl = ctk.CTkLabel(
                row,
                text=f"{step['id']}. {step['task']}",
                font=(FONTS["family"], FONTS["size_xs"]),
                text_color=self._theme.get("text_muted", "#555555"),
                anchor="w",
            )
            lbl.grid(row=0, column=1, sticky="w")

            self._rows[step["id"]] = {"dot": dot, "lbl": lbl}

        # Summary row
        self._status_lbl.configure(text=f"{len(steps)} steps")

    def update_step(self, step_id: int, status: str) -> None:
        """Update a single step's status. Thread-safe via .after."""
        self.after(0, self._do_update_step, step_id, status)

    def _do_update_step(self, step_id: int, status: str) -> None:
        row = self._rows.get(step_id)
        if not row:
            return
        dot_char, color_key = _STATUS_META.get(status, ("○", "text_muted"))
        color = self._theme.get(color_key, "#555555")
        row["dot"].configure(text=dot_char, text_color=color)
        # Highlight running step label
        if status == "running":
            row["lbl"].configure(text_color=self._theme.get("text_primary", "#f0f0f0"))
        elif status in ("done", "failed"):
            row["lbl"].configure(
                text_color=self._theme.get("text_secondary", "#888888")
            )

    def set_summary(self, text: str) -> None:
        self.after(0, lambda: self._status_lbl.configure(text=text))

    def clear(self) -> None:
        self.after(0, self._do_clear)

    def _do_clear(self) -> None:
        for widget in self.grid_slaves():
            if hasattr(widget, "_plan_row"):
                widget.destroy()
        self._rows.clear()
        self._status_lbl.configure(text="")
