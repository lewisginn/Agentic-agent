"""
multi_agent_view.py
───────────────────
Two-column panel that displays a live two-agent conversation.

Layout:
  ┌──────────────────────┬──────────────────────┐
  │  🤖 Agent A (Builder)│  🔍 Agent B (Reviewer)│
  │  ─────────────────── │  ─────────────────── │
  │  Round 1 response…   │  Round 1 response…   │
  │  Round 2 response…   │  Round 2 response…   │
  └──────────────────────┴──────────────────────┘

Usage:
    view = MultiAgentView(parent, theme=theme)
    view.set_agent_names("Builder", "Reviewer")
    view.add_message("A", "Builder", "Here is my plan…")
    view.add_message("B", "Reviewer", "I see a flaw here…")
    view.clear()
"""

from __future__ import annotations

import textwrap

import customtkinter as ctk

from gui.assets.styles import FONTS


class MultiAgentView(ctk.CTkFrame):
    """
    Side-by-side scrollable conversation view for two agents.
    """

    _BUBBLE_WRAP = 72   # chars before soft wrap in message bubbles

    def __init__(self, parent, theme: dict, **kwargs):
        super().__init__(
            parent,
            fg_color=theme.get("bg_main", "#0f0f0f"),
            corner_radius=0,
            **kwargs,
        )
        self._theme = theme
        self._agent_a_name = "Agent A"
        self._agent_b_name = "Agent B"
        self._build_ui()

    # ── Build layout ─────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Column headers
        self._hdr_a = self._make_header("A")
        self._hdr_a.grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=(0, 2))

        self._hdr_b = self._make_header("B")
        self._hdr_b.grid(row=0, column=1, sticky="ew", padx=(2, 0), pady=(0, 2))

        # Scroll areas
        self._scroll_a = ctk.CTkScrollableFrame(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            corner_radius=8,
        )
        self._scroll_a.grid(row=1, column=0, sticky="nsew", padx=(0, 2))
        self._scroll_a.grid_columnconfigure(0, weight=1)

        self._scroll_b = ctk.CTkScrollableFrame(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            corner_radius=8,
        )
        self._scroll_b.grid(row=1, column=1, sticky="nsew", padx=(2, 0))
        self._scroll_b.grid_columnconfigure(0, weight=1)

        self._row_a = 0
        self._row_b = 0

    def _make_header(self, agent: str) -> ctk.CTkFrame:
        accent = (
            self._theme.get("accent", "#4a9eff") if agent == "A"
            else self._theme.get("success", "#4caf50")
        )
        frm = ctk.CTkFrame(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            corner_radius=8,
        )
        icon = "🤖" if agent == "A" else "🔍"
        name = self._agent_a_name if agent == "A" else self._agent_b_name
        lbl  = ctk.CTkLabel(
            frm,
            text=f"{icon}  {name}",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=accent,
            anchor="w",
        )
        lbl.pack(side="left", padx=12, pady=6)
        if agent == "A":
            self._hdr_lbl_a = lbl
        else:
            self._hdr_lbl_b = lbl
        return frm

    # ── Public API ───────────────────────────────────────────

    def set_agent_names(self, name_a: str, name_b: str) -> None:
        """Update the column header labels."""
        self.after(0, self._do_set_names, name_a, name_b)

    def _do_set_names(self, name_a: str, name_b: str):
        self._agent_a_name = name_a
        self._agent_b_name = name_b
        self._hdr_lbl_a.configure(text=f"🤖  {name_a}")
        self._hdr_lbl_b.configure(text=f"🔍  {name_b}")

    def add_message(self, agent: str, name: str, message: str, round_num: int = 0) -> None:
        """Append a message bubble to the appropriate column. Thread-safe."""
        self.after(0, self._do_add_message, agent, name, message, round_num)

    def _do_add_message(self, agent: str, name: str, message: str, round_num: int):
        is_a   = agent == "A"
        scroll = self._scroll_a if is_a else self._scroll_b
        accent = (
            self._theme.get("accent", "#4a9eff") if is_a
            else self._theme.get("success", "#4caf50")
        )

        # Round badge
        if round_num:
            badge = ctk.CTkLabel(
                scroll,
                text=f"── Round {round_num} ──",
                font=(FONTS["family"], FONTS["size_xs"]),
                text_color=self._theme.get("text_muted", "#555555"),
                anchor="center",
            )
            row = self._row_a if is_a else self._row_b
            badge.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 2))
            if is_a:
                self._row_a += 1
            else:
                self._row_b += 1

        # Message bubble
        bubble = ctk.CTkFrame(
            scroll,
            fg_color=self._theme.get("bg_main", "#0f0f0f"),
            corner_radius=8,
        )
        row = self._row_a if is_a else self._row_b
        bubble.grid(row=row, column=0, sticky="ew", padx=8, pady=4)
        bubble.grid_columnconfigure(0, weight=1)

        # Name label inside bubble
        ctk.CTkLabel(
            bubble,
            text=name,
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            text_color=accent,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(6, 2))

        # Message text (wrapped)
        wrapped = textwrap.fill(message, width=self._BUBBLE_WRAP)
        ctk.CTkLabel(
            bubble,
            text=wrapped,
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            anchor="w",
            justify="left",
            wraplength=320,
        ).grid(row=1, column=0, sticky="w", padx=10, pady=(0, 8))

        if is_a:
            self._row_a += 1
        else:
            self._row_b += 1

        # Auto-scroll to bottom
        scroll.after(50, lambda: scroll._parent_canvas.yview_moveto(1.0))

    def clear(self) -> None:
        """Remove all message bubbles."""
        self.after(0, self._do_clear)

    def _do_clear(self):
        for widget in self._scroll_a.winfo_children():
            widget.destroy()
        for widget in self._scroll_b.winfo_children():
            widget.destroy()
        self._row_a = 0
        self._row_b = 0
