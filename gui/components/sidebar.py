"""
sidebar.py
──────────
Collapsible sidebar with:
  • Chat session history list
  • New chat button
  • RAG knowledge base document list
  • Settings shortcut
  • Smooth slide-open / close animation
"""

from __future__ import annotations

import time
from typing import Callable

import customtkinter as ctk

from gui.assets.styles import FONTS, LAYOUT


class Sidebar(ctk.CTkFrame):
    """
    A collapsible left sidebar.

    Exposes:
      on_new_chat(callback)        — called when "New Chat" is clicked
      on_session_select(callback)  — called with session dict when a history item is clicked
      on_settings(callback)        — called when settings gear is clicked
      on_loss_curve(callback)        — called when "Training Monitor" is clicked
      on_harvest(callback)           — called when "Harvest Data" is clicked
      on_wizard(callback)            — called when "Launch Wizard" is clicked
      on_data_dashboard(callback)    — called when "Data Dashboard" is clicked
      load_sessions(sessions)      — populate the history list
      load_sources(sources)        — populate the RAG sources list
      set_expanded(bool)           — expand or collapse programmatically
    """

    def __init__(
        self,
        parent,
        theme: dict,
        on_new_chat: Callable | None = None,
        on_session_select: Callable | None = None,
        on_settings: Callable | None = None,
        on_rag_manage: Callable | None = None,
        on_train: Callable | None = None,
        on_loss_curve: Callable | None = None,
        on_harvest: Callable | None = None,
        on_wizard: Callable | None = None,
        on_data_dashboard: Callable | None = None,
        **kwargs,
    ):
        self._theme             = theme
        self._on_new_chat       = on_new_chat
        self._on_session_select = on_session_select
        self._on_settings       = on_settings
        self._on_rag_manage     = on_rag_manage
        self._on_train          = on_train
        self._on_loss_curve     = on_loss_curve
        self._on_harvest        = on_harvest
        self._on_wizard         = on_wizard
        self._on_data_dashboard = on_data_dashboard
        self._expanded          = True
        self._full_width        = LAYOUT["sidebar_width"]
        self._min_width         = LAYOUT["sidebar_min_width"]

        super().__init__(
            parent,
            width=self._full_width,
            fg_color=theme.get("bg_sidebar", "#141414"),
            corner_radius=0,
            **kwargs,
        )
        self.grid_propagate(False)
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(3, weight=1)   # Session list expands
        self.grid_columnconfigure(0, weight=1)

        # ── Header ────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=8, pady=(12, 6))
        hdr.grid_columnconfigure(0, weight=1)

        self._logo = ctk.CTkLabel(
            hdr,
            text="⬡ LocalAgent",
            font=(FONTS["family"], FONTS["size_lg"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
            anchor="w",
        )
        self._logo.grid(row=0, column=0, sticky="w")

        self._toggle_btn = ctk.CTkButton(
            hdr,
            text="◀",
            width=28, height=28,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self.toggle,
        )
        self._toggle_btn.grid(row=0, column=1, sticky="e")

        # ── New Chat button ───────────────────────────────────
        self._new_btn = ctk.CTkButton(
            self,
            text="✦  New Chat",
            height=36,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#69b3ff"),
            font=(FONTS["family"], FONTS["size_base"], "bold"),
            corner_radius=8,
            command=self._on_new_chat,
        )
        self._new_btn.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 8))

        # ── Section: Chat History ────────────────────────────
        self._hist_label = ctk.CTkLabel(
            self,
            text="RECENTS",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="w",
        )
        self._hist_label.grid(row=2, column=0, sticky="w", padx=12, pady=(4, 2))

        self._session_list = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=self._theme.get("scrollbar", "#2a2a2a"),
        )
        self._session_list.grid(row=3, column=0, sticky="nsew", padx=4, pady=0)
        self._session_list.grid_columnconfigure(0, weight=1)

        # ── Separator ─────────────────────────────────────────
        ctk.CTkFrame(
            self, height=1, fg_color=self._theme.get("border", "#2a2a2a")
        ).grid(row=4, column=0, sticky="ew", padx=0, pady=4)

        # ── Section: Knowledge Base ───────────────────────────
        kb_row = ctk.CTkFrame(self, fg_color="transparent")
        kb_row.grid(row=5, column=0, sticky="ew", padx=8, pady=(4, 2))
        kb_row.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            kb_row,
            text="KNOWLEDGE BASE",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            kb_row,
            text="+ Add",
            width=44, height=22,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("accent", "#4a9eff"),
            font=(FONTS["family"], FONTS["size_xs"]),
            corner_radius=4,
            command=self._on_rag_manage,
        ).grid(row=0, column=1, sticky="e")

        self._kb_count = ctk.CTkLabel(
            self,
            text="0 documents indexed",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="w",
        )
        self._kb_count.grid(row=6, column=0, sticky="w", padx=12, pady=(0, 6))

        # ── Bottom toolbar ────────────────────────────────────
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=7, column=0, sticky="ew", padx=8, pady=(4, 10))

        ctk.CTkButton(
            bottom,
            text="⚗  Fine-Tune Model",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_train,
        ).pack(fill="x")

        ctk.CTkButton(
            bottom,
            text="📈  Training Monitor",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_loss_curve,
        ).pack(fill="x")

        ctk.CTkButton(
            bottom,
            text="🌱  Harvest Data",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_harvest,
        ).pack(fill="x")

        ctk.CTkButton(
            bottom,
            text="🚦  Launch Wizard",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_wizard,
        ).pack(fill="x")

        ctk.CTkButton(
            bottom,
            text="📊  Data Dashboard",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_data_dashboard,
        ).pack(fill="x")

        ctk.CTkButton(
            bottom,
            text="⚙  Settings",
            height=32,
            fg_color="transparent",
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            anchor="w",
            command=self._on_settings,
        ).pack(fill="x")

    # ── Public API ─────────────────────────────────────────────

    def load_sessions(self, sessions: list[dict]) -> None:
        """Populate the session history list."""
        self.after(0, self._render_sessions, sessions)

    def load_rag_count(self, count: int) -> None:
        self.after(0, lambda: self._kb_count.configure(
            text=f"{count:,} document chunks indexed"
        ))

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self.set_expanded(self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        target = self._full_width if expanded else self._min_width
        self.configure(width=target)
        # Show/hide text elements
        state = "normal" if expanded else "hidden"
        for widget in [self._logo, self._new_btn, self._hist_label,
                       self._session_list, self._kb_count]:
            try:
                widget.grid() if expanded else widget.grid_remove()
            except Exception:
                pass
        icon = "◀" if expanded else "▶"
        self._toggle_btn.configure(text=icon)

    # ── Internal ───────────────────────────────────────────────

    def _render_sessions(self, sessions: list[dict]) -> None:
        for widget in self._session_list.winfo_children():
            widget.destroy()

        if not sessions:
            ctk.CTkLabel(
                self._session_list,
                text="No chats yet",
                font=(FONTS["family"], FONTS["size_xs"]),
                text_color=self._theme.get("text_muted", "#555555"),
            ).grid(row=0, column=0, pady=8)
            return

        for i, sess in enumerate(sessions):
            title  = sess.get("title", sess.get("id", f"Chat {i+1}"))
            if len(title) > 32:
                title = title[:32] + "…"

            btn = ctk.CTkButton(
                self._session_list,
                text=title,
                height=32,
                fg_color="transparent",
                hover_color=self._theme.get("surface_hover", "#252525"),
                text_color=self._theme.get("text_secondary", "#888888"),
                font=(FONTS["family"], FONTS["size_sm"]),
                anchor="w",
                command=lambda s=sess: self._on_session_select and self._on_session_select(s),
            )
            btn.grid(row=i, column=0, sticky="ew", padx=2, pady=1)
