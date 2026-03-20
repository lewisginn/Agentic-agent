"""
arena_view.py  (v2 — full user-friendly UX)
─────────────────────────────────────────────
Agent Arena panel with three left-panel tabs:

  [My Agents]  [Browse Library]  [Settings]

My Agents:
  • Scrollable cards for every agent in the agents/ folder
  • ✏️ Edit  ❌ Delete  ☑ Enable/disable per-run
  • ➕ Create New Agent  (opens AgentCreatorDialog, no YAML needed)

Browse Library:
  • Category filter buttons
  • Grid of pre-built agent cards from agent_library.py
  • "📥 Add to My Agents" one-click install
  • Search/filter bar

Settings:
  • Rounds slider  1-8
  • Speaking order: round-robin / random
  • Synthesise toggle
  • 📁 Workspace folder selector — agents work in this folder
  • 📂 Agents folder selector
"""

from __future__ import annotations

import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
import yaml

from config import get_config
from core.agent_arena import AgentArena, ArenaAgent, PROJECT_ROOT
from core.llm_client import LLMClient
from gui.assets.agent_library import AGENT_TEMPLATES, CATEGORIES
from gui.assets.styles import FONTS


class ArenaView(ctk.CTkFrame):
    """Full Arena panel — plug into row 1 of the main grid."""

    def __init__(
        self,
        parent,
        theme: dict,
        llm_client: LLMClient,
        on_synthesis: Callable[[str], None] | None = None,
        **kwargs,
    ):
        super().__init__(
            parent,
            fg_color=theme.get("bg_main", "#0f0f0f"),
            corner_radius=0,
            **kwargs,
        )
        self._theme     = theme
        self._llm       = llm_client
        self._on_synth  = on_synthesis
        self._arena     = AgentArena(llm_client)
        self._running   = False
        self._loop_mode = False          # continuous auto-train mode
        self._loop_run_count = 0         # how many runs completed
        self._loop_topic: str = ""       # topic kept for looping
        self._arena_thread: threading.Thread | None = None
        self._active_tab = "my_agents"

        # Agent enabled toggles: name → BooleanVar
        self._enabled_vars: dict[str, tk.BooleanVar] = {}

        # Workspace for agents to operate in.
        # Priority: config.yaml workspace.default_directory → project root.
        # "." in config means project root — never the user's home dir.
        cfg = get_config()
        raw_ws = cfg.get("workspace.default_directory", ".")
        if raw_ws in (".", ""):
            ws_resolved = str(PROJECT_ROOT)
        else:
            ws_resolved = str(Path(raw_ws).expanduser().resolve())

        self._workspace_path = tk.StringVar(value=ws_resolved)

        self._build_ui()
        self._load_my_agents()

    # ══════════════════════════════════════════════════════════
    # UI BUILD
    # ══════════════════════════════════════════════════════════

    def _build_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # ── Top header ────────────────────────────────────────
        hdr = ctk.CTkFrame(
            self, fg_color=self._theme.get("bg_header", "#111111"), corner_radius=0
        )
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        hdr.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            hdr,
            text="🏟  Agent Arena",
            font=(FONTS["family"], FONTS["size_md"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
        ).grid(row=0, column=0, padx=14, pady=8, sticky="w")

        self._status_lbl = ctk.CTkLabel(
            hdr,
            text="Select agents and type a topic below to start",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._status_lbl.grid(row=0, column=1, padx=8, sticky="w")

        # Start/Stop in header
        self._start_btn = ctk.CTkButton(
            hdr,
            text="▶  Start",
            width=90, height=30,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._start_arena,
        )
        self._start_btn.grid(row=0, column=2, padx=(4, 4), pady=6)

        self._stop_btn = ctk.CTkButton(
            hdr,
            text="⏹  Stop",
            width=90, height=30,
            fg_color=self._theme.get("danger", "#e53935"),
            hover_color=self._theme.get("danger_hover", "#c62828"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._stop_arena,
        )
        # hidden until running

        # 🔁 Loop / continuous training toggle
        self._loop_btn = ctk.CTkButton(
            hdr,
            text="🔁 Loop",
            width=82, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_muted", "#555555"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            corner_radius=14,
            command=self._toggle_loop,
        )
        self._loop_btn.grid(row=0, column=3, padx=(0, 4), pady=6)

        # Run counter (shown during loop mode)
        self._run_count_lbl = ctk.CTkLabel(
            hdr, text="",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._run_count_lbl.grid(row=0, column=4, padx=(0, 12), pady=6)

        # ── Left panel (tabs + content) ───────────────────────
        self._left = ctk.CTkFrame(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            corner_radius=0,
            width=270,
        )
        self._left.grid(row=1, column=0, sticky="nsew")
        self._left.grid_propagate(False)
        self._left.grid_rowconfigure(1, weight=1)
        self._left.grid_columnconfigure(0, weight=1)

        # Tab bar
        tab_bar = ctk.CTkFrame(
            self._left,
            fg_color=self._theme.get("bg_main", "#0f0f0f"),
            corner_radius=0,
            height=36,
        )
        tab_bar.grid(row=0, column=0, sticky="ew")
        tab_bar.grid_columnconfigure((0, 1, 2), weight=1)

        self._tab_btns: dict[str, ctk.CTkButton] = {}
        for i, (key, label) in enumerate([
            ("my_agents",  "My Agents"),
            ("library",    "Library"),
            ("settings",   "Settings"),
        ]):
            btn = ctk.CTkButton(
                tab_bar,
                text=label,
                height=34,
                fg_color=self._theme.get("accent", "#4a9eff") if key == "my_agents"
                         else self._theme.get("bg_main", "#0f0f0f"),
                hover_color=self._theme.get("accent_hover", "#357abd"),
                text_color="white" if key == "my_agents"
                           else self._theme.get("text_muted", "#555555"),
                font=(FONTS["family"], FONTS["size_xs"], "bold"),
                corner_radius=0,
                command=lambda k=key: self._switch_tab(k),
            )
            btn.grid(row=0, column=i, sticky="ew")
            self._tab_btns[key] = btn

        # Content area (swapped by _switch_tab)
        self._content_frame = ctk.CTkFrame(
            self._left,
            fg_color="transparent",
            corner_radius=0,
        )
        self._content_frame.grid(row=1, column=0, sticky="nsew")
        self._content_frame.grid_rowconfigure(0, weight=1)
        self._content_frame.grid_columnconfigure(0, weight=1)

        # Build all three tab panels (only one visible at a time)
        self._panel_my    = self._build_my_agents_panel(self._content_frame)
        self._panel_lib   = self._build_library_panel(self._content_frame)
        self._panel_set   = self._build_settings_panel(self._content_frame)

        self._panel_my.grid(row=0, column=0, sticky="nsew")

        # ── Right: conversation feed ──────────────────────────
        right = ctk.CTkFrame(
            self, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_rowconfigure(1, weight=1)   # row 0 = topic bar, 1 = feed
        right.grid_columnconfigure(0, weight=1)

        # ── Topic input bar ───────────────────────────────────
        topic_bar = ctk.CTkFrame(
            right, fg_color=self._theme.get("bg_input", "#1a1a1a"), corner_radius=0,
            border_width=1, border_color=self._theme.get("border", "#2a2a2a"),
        )
        topic_bar.grid(row=0, column=0, sticky="ew")
        topic_bar.grid_columnconfigure(0, weight=1)

        self._topic_entry = ctk.CTkEntry(
            topic_bar,
            placeholder_text="Enter a debate topic or question, then click ▶ Start…",
            height=36,
            fg_color=self._theme.get("bg_input", "#1a1a1a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            placeholder_text_color=self._theme.get("text_muted", "#555555"),
            border_width=0,
            font=(FONTS["family"], FONTS["size_sm"]),
        )
        self._topic_entry.grid(row=0, column=0, sticky="ew", padx=(10, 4), pady=4)
        self._topic_entry.bind("<Return>", lambda e: self._start_arena())

        ctk.CTkButton(
            topic_bar,
            text="▶",
            width=36, height=30,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_md"], "bold"),
            command=self._start_arena,
        ).grid(row=0, column=1, padx=(0, 6), pady=4)

        self._feed = ctk.CTkScrollableFrame(
            right, fg_color=self._theme.get("bg_chat", "#161616"), corner_radius=0
        )
        self._feed.grid(row=1, column=0, sticky="nsew")
        self._feed.grid_columnconfigure(0, weight=1)
        self._feed_row = 0
        self._last_round = 0

        # Synthesis section
        synth_hdr = ctk.CTkFrame(
            right, fg_color=self._theme.get("surface", "#1e1e1e"), corner_radius=0
        )
        synth_hdr.grid(row=2, column=0, sticky="ew")
        ctk.CTkLabel(
            synth_hdr,
            text="📋  Moderator Synthesis",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self._theme.get("text_secondary", "#888888"),
            anchor="w",
        ).pack(side="left", padx=12, pady=5)

        self._synth_box = ctk.CTkTextbox(
            right,
            height=110,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            wrap="word",
            border_width=0,
        )
        self._synth_box.grid(row=3, column=0, sticky="ew")
        self._synth_box.insert("1.0", "Synthesis will appear here after all rounds complete.")
        self._synth_box.configure(state="disabled")

    # ══════════════════════════════════════════════════════════
    # TAB PANELS
    # ══════════════════════════════════════════════════════════

    def _build_my_agents_panel(self, parent) -> ctk.CTkFrame:
        pnl = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
        pnl.grid_rowconfigure(1, weight=1)
        pnl.grid_columnconfigure(0, weight=1)

        # Action bar
        act = ctk.CTkFrame(pnl, fg_color="transparent")
        act.grid(row=0, column=0, sticky="ew", padx=8, pady=6)

        ctk.CTkButton(
            act,
            text="➕ Create Agent",
            height=30,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            command=self._open_creator,
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            act,
            text="🔄 Reload",
            width=70, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._load_my_agents,
        ).pack(side="left")

        ctk.CTkButton(
            act,
            text="📂",
            width=34, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self._browse_agents_folder,
        ).pack(side="right")

        # Scrollable card list
        self._my_scroll = ctk.CTkScrollableFrame(
            pnl, fg_color="transparent", corner_radius=0
        )
        self._my_scroll.grid(row=1, column=0, sticky="nsew", padx=4)
        self._my_scroll.grid_columnconfigure(0, weight=1)
        self._my_card_row = 0

        return pnl

    def _build_library_panel(self, parent) -> ctk.CTkFrame:
        pnl = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
        pnl.grid_rowconfigure(2, weight=1)
        pnl.grid_columnconfigure(0, weight=1)

        # Search bar
        self._lib_search = ctk.CTkEntry(
            pnl,
            placeholder_text="🔍  Search agents…",
            height=32,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            border_color=self._theme.get("border", "#2a2a2a"),
            font=(FONTS["family"], FONTS["size_sm"]),
        )
        self._lib_search.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        self._lib_search.bind("<KeyRelease>", lambda e: self._filter_library())

        # Category filter buttons
        cat_scroll = ctk.CTkScrollableFrame(
            pnl,
            fg_color="transparent",
            height=36,
            orientation="horizontal",
        )
        cat_scroll.grid(row=1, column=0, sticky="ew", padx=4)

        self._active_cat = tk.StringVar(value="All")
        self._cat_btns: dict[str, ctk.CTkButton] = {}

        for cat in ["All"] + CATEGORIES:
            btn = ctk.CTkButton(
                cat_scroll,
                text=cat,
                height=26,
                width=max(60, len(cat) * 8),
                fg_color=self._theme.get("accent", "#4a9eff") if cat == "All"
                         else self._theme.get("surface", "#1e1e1e"),
                hover_color=self._theme.get("accent_hover", "#357abd"),
                text_color="white" if cat == "All"
                           else self._theme.get("text_muted", "#555555"),
                font=(FONTS["family"], FONTS["size_xs"]),
                corner_radius=12,
                command=lambda c=cat: self._set_category(c),
            )
            btn.pack(side="left", padx=2)
            self._cat_btns[cat] = btn

        # Library card list
        self._lib_scroll = ctk.CTkScrollableFrame(
            pnl, fg_color="transparent", corner_radius=0
        )
        self._lib_scroll.grid(row=2, column=0, sticky="nsew", padx=4, pady=4)
        self._lib_scroll.grid_columnconfigure(0, weight=1)

        self._lib_card_widgets: list[tuple[ctk.CTkFrame, dict]] = []
        # Defer card rendering to after the event loop starts — creating
        # 100+ CTk widgets synchronously during __init__ delays mainloop().
        self.after(0, self._render_library_cards)

        return pnl

    def _build_settings_panel(self, parent) -> ctk.CTkFrame:
        t   = self._theme
        pnl = ctk.CTkScrollableFrame(parent, fg_color="transparent", corner_radius=0)
        pnl.grid_columnconfigure(0, weight=1)

        def label(text):
            ctk.CTkLabel(
                pnl,
                text=text,
                font=(FONTS["family"], FONTS["size_xs"], "bold"),
                text_color=t.get("text_secondary", "#888888"),
                anchor="w",
            ).pack(fill="x", padx=12, pady=(14, 2))

        # Rounds
        label("Rounds per agent")
        rw = ctk.CTkFrame(pnl, fg_color="transparent")
        rw.pack(fill="x", padx=12)
        rw.grid_columnconfigure(0, weight=1)
        self._rounds_var = tk.IntVar(value=3)
        ctk.CTkSlider(
            rw,
            from_=1, to=8, number_of_steps=7,
            variable=self._rounds_var,
            button_color=t.get("accent", "#4a9eff"),
            progress_color=t.get("accent_hover", "#357abd"),
            command=lambda v: self._rounds_lbl.configure(text=str(int(float(v)))),
        ).grid(row=0, column=0, sticky="ew")
        self._rounds_lbl = ctk.CTkLabel(
            rw, text="3",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=t.get("accent", "#4a9eff"), width=24,
        )
        self._rounds_lbl.grid(row=0, column=1, padx=(6, 0))

        # Speaking order
        label("Speaking order")
        self._order_var = tk.StringVar(value="round_robin")
        ctk.CTkOptionMenu(
            pnl,
            values=["round_robin", "random"],
            variable=self._order_var,
            fg_color=t.get("surface", "#1e1e1e"),
            button_color=t.get("accent", "#4a9eff"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
        ).pack(fill="x", padx=12)

        # Synthesise
        self._synth_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            pnl,
            text="Moderator synthesis at end",
            variable=self._synth_var,
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=t.get("text_primary", "#f0f0f0"),
            fg_color=t.get("accent", "#4a9eff"),
            checkbox_width=18,
            checkbox_height=18,
        ).pack(anchor="w", padx=12, pady=(16, 4))

        # ── Workspace folder ──────────────────────────────────
        label("📁  Agent Workspace Folder")
        ctk.CTkLabel(
            pnl,
            text="Agents can read & write files in this folder.\nDrop files here for agents to analyse.",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=t.get("text_muted", "#555555"),
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 4))

        ws_row = ctk.CTkFrame(pnl, fg_color="transparent")
        ws_row.pack(fill="x", padx=12)
        ws_row.grid_columnconfigure(0, weight=1)

        self._ws_entry = ctk.CTkEntry(
            ws_row,
            textvariable=self._workspace_path,
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_secondary", "#888888"),
            border_color=t.get("border", "#2a2a2a"),
            font=(FONTS["family_mono"], FONTS["size_xs"]),
            height=30,
            state="readonly",
        )
        self._ws_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            ws_row,
            text="Browse",
            width=70, height=30,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("accent", "#4a9eff"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._browse_workspace,
        ).grid(row=0, column=1)

        ctk.CTkButton(
            ws_row,
            text="📂",
            width=34, height=30,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=lambda: self._open_in_explorer(self._workspace_path.get()),
        ).grid(row=0, column=2, padx=(4, 0))

        # Agents folder
        label("🗂️  Agents Folder  (where .yaml files live)")
        af_row = ctk.CTkFrame(pnl, fg_color="transparent")
        af_row.pack(fill="x", padx=12)
        af_row.grid_columnconfigure(0, weight=1)

        self._agents_dir_var = tk.StringVar(value=str(self._arena.get_agents_dir()))
        self._af_entry = ctk.CTkEntry(
            af_row,
            textvariable=self._agents_dir_var,
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_secondary", "#888888"),
            border_color=t.get("border", "#2a2a2a"),
            font=(FONTS["family_mono"], FONTS["size_xs"]),
            height=30,
            state="readonly",
        )
        self._af_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            af_row,
            text="Browse",
            width=70, height=30,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("accent", "#4a9eff"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._browse_agents_folder,
        ).grid(row=0, column=1)

        ctk.CTkButton(
            af_row,
            text="📂",
            width=34, height=30,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=lambda: self._open_in_explorer(self._agents_dir_var.get()),
        ).grid(row=0, column=2, padx=(4, 0))

        return pnl

    # ══════════════════════════════════════════════════════════
    # TAB SWITCHING
    # ══════════════════════════════════════════════════════════

    def _switch_tab(self, key: str) -> None:
        self._active_tab = key
        # Style tab buttons
        for k, btn in self._tab_btns.items():
            if k == key:
                btn.configure(
                    fg_color=self._theme.get("accent", "#4a9eff"),
                    text_color="white",
                )
            else:
                btn.configure(
                    fg_color=self._theme.get("bg_main", "#0f0f0f"),
                    text_color=self._theme.get("text_muted", "#555555"),
                )
        # Show/hide panels
        panels = {
            "my_agents": self._panel_my,
            "library":   self._panel_lib,
            "settings":  self._panel_set,
        }
        for k, pnl in panels.items():
            if k == key:
                pnl.grid(row=0, column=0, sticky="nsew")
            else:
                pnl.grid_remove()

    # ══════════════════════════════════════════════════════════
    # MY AGENTS TAB
    # ══════════════════════════════════════════════════════════

    def _load_my_agents(self) -> None:
        agents = self._arena.load_agents()
        self.after(0, self._rebuild_my_cards, agents)

    def _rebuild_my_cards(self, agents: list[ArenaAgent]) -> None:
        for w in self._my_scroll.winfo_children():
            w.destroy()
        self._enabled_vars.clear()
        self._my_card_row = 0

        if not agents:
            ctk.CTkLabel(
                self._my_scroll,
                text="No agents yet.\n\nClick  ➕ Create Agent\nor browse the Library to add some.",
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_muted", "#555555"),
                justify="center",
            ).grid(row=0, column=0, pady=30, padx=20)
            return

        for agent in agents:
            self._make_my_card(agent)

    def _make_my_card(self, agent: ArenaAgent) -> None:
        t   = self._theme
        var = tk.BooleanVar(value=True)
        self._enabled_vars[agent.name] = var

        card = ctk.CTkFrame(
            self._my_scroll,
            fg_color=t.get("surface", "#1e1e1e"),
            corner_radius=8,
        )
        card.grid(row=self._my_card_row, column=0, sticky="ew", padx=6, pady=3)
        card.grid_columnconfigure(1, weight=1)
        self._my_card_row += 1

        # Color strip
        ctk.CTkFrame(card, fg_color=agent.color, width=5, corner_radius=0
                     ).grid(row=0, column=0, rowspan=3, sticky="ns", padx=(0, 0))

        # Icon + name
        ctk.CTkLabel(
            card,
            text=f"{agent.icon}  {agent.name}",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=t.get("text_primary", "#f0f0f0"),
            anchor="w",
        ).grid(row=0, column=1, padx=(8, 4), pady=(7, 1), sticky="w")

        ctk.CTkLabel(
            card,
            text=agent.role,
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=t.get("text_muted", "#555555"),
            anchor="w",
        ).grid(row=1, column=1, padx=(8, 4), pady=(0, 6), sticky="w")

        # Buttons: enabled checkbox + edit + delete
        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.grid(row=0, column=2, rowspan=2, padx=4, pady=4, sticky="e")

        ctk.CTkCheckBox(
            btn_frame, text="", variable=var,
            width=20, checkbox_width=16, checkbox_height=16,
            fg_color=agent.color, hover_color=agent.color,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            btn_frame,
            text="✏️", width=28, height=26,
            fg_color="transparent",
            hover_color=t.get("surface_hover", "#252525"),
            font=(FONTS["family"], 13),
            command=lambda a=agent: self._edit_agent(a),
        ).pack(side="left", padx=1)

        ctk.CTkButton(
            btn_frame,
            text="❌", width=28, height=26,
            fg_color="transparent",
            hover_color=t.get("danger", "#e53935"),
            font=(FONTS["family"], 13),
            command=lambda a=agent: self._delete_agent(a),
        ).pack(side="left", padx=1)

    def _open_creator(self) -> None:
        from gui.components.agent_creator_dialog import AgentCreatorDialog
        AgentCreatorDialog(
            self,
            theme=self._theme,
            agents_dir=self._arena.get_agents_dir(),
            on_save=lambda _: self._load_my_agents(),
        )

    def _edit_agent(self, agent: ArenaAgent) -> None:
        from gui.components.agent_creator_dialog import AgentCreatorDialog
        existing = {
            "name":        agent.name,
            "icon":        agent.icon,
            "color":       agent.color,
            "role":        agent.role,
            "persona":     agent.persona,
            "temperature": agent.temperature,
            "max_tokens":  agent.max_tokens,
            "model":       agent.model,
        }
        AgentCreatorDialog(
            self,
            theme=self._theme,
            agents_dir=self._arena.get_agents_dir(),
            on_save=lambda _: self._load_my_agents(),
            existing=existing,
        )

    def _delete_agent(self, agent: ArenaAgent) -> None:
        if not messagebox.askyesno(
            "Delete Agent",
            f"Delete '{agent.name}'? This removes the .yaml file.",
        ):
            return
        agents_dir = self._arena.get_agents_dir()
        safe = "".join(c for c in agent.name if c.isalnum() or c in " _-").strip().replace(" ", "_").lower()
        for ext in (".yaml", ".yml", ".json"):
            candidate = agents_dir / f"{safe}{ext}"
            if candidate.exists():
                candidate.unlink()
                break
        self._load_my_agents()

    # ══════════════════════════════════════════════════════════
    # LIBRARY TAB
    # ══════════════════════════════════════════════════════════

    def _render_library_cards(self, filter_text: str = "", category: str = "All") -> None:
        for w in self._lib_scroll.winfo_children():
            w.destroy()
        self._lib_card_widgets.clear()

        row = 0
        for tmpl in AGENT_TEMPLATES:
            if category != "All" and tmpl.get("category", "") != category:
                continue
            if filter_text and filter_text.lower() not in (
                tmpl["name"] + tmpl.get("description", "") + tmpl.get("role", "")
            ).lower():
                continue

            card = self._make_library_card(tmpl, row)
            self._lib_card_widgets.append((card, tmpl))
            row += 1

        if row == 0:
            ctk.CTkLabel(
                self._lib_scroll,
                text="No agents match your search.",
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_muted", "#555555"),
            ).grid(row=0, column=0, pady=20)

    def _make_library_card(self, tmpl: dict, row: int) -> ctk.CTkFrame:
        t   = self._theme
        color = tmpl.get("color", "#888888")
        card = ctk.CTkFrame(
            self._lib_scroll,
            fg_color=t.get("surface", "#1e1e1e"),
            corner_radius=8,
        )
        card.grid(row=row, column=0, sticky="ew", padx=6, pady=3)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkFrame(card, fg_color=color, width=5, corner_radius=0
                     ).grid(row=0, column=0, rowspan=3, sticky="ns")

        ctk.CTkLabel(
            card,
            text=f"{tmpl.get('icon','🤖')}  {tmpl['name']}",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=t.get("text_primary", "#f0f0f0"),
            anchor="w",
        ).grid(row=0, column=1, padx=(8, 4), pady=(7, 1), sticky="w")

        ctk.CTkLabel(
            card,
            text=tmpl.get("description", ""),
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=t.get("text_muted", "#555555"),
            anchor="w",
            wraplength=160,
            justify="left",
        ).grid(row=1, column=1, padx=(8, 4), pady=(0, 6), sticky="w")

        ctk.CTkButton(
            card,
            text="📥 Add",
            width=64, height=26,
            fg_color=color,
            hover_color=t.get("surface_hover", "#252525"),
            text_color="white",
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            corner_radius=12,
            command=lambda tpl=tmpl: self._install_library_agent(tpl),
        ).grid(row=0, column=2, rowspan=2, padx=6, pady=4)

        return card

    def _install_library_agent(self, tmpl: dict) -> None:
        """Write template as a .yaml file into the agents folder."""
        agents_dir = self._arena.get_agents_dir()
        agents_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c for c in tmpl["name"] if c.isalnum() or c in " _-"
                       ).strip().replace(" ", "_").lower()
        out  = agents_dir / f"{safe}.yaml"
        with open(out, "w", encoding="utf-8") as f:
            yaml.dump(tmpl, f, allow_unicode=True, sort_keys=False)
        self._load_my_agents()
        self._switch_tab("my_agents")
        self._set_status(f"✅  {tmpl['name']} added to My Agents")

    def _filter_library(self) -> None:
        text = self._lib_search.get().strip()
        cat  = self._active_cat.get()
        self._render_library_cards(filter_text=text, category=cat)

    def _set_category(self, cat: str) -> None:
        self._active_cat.set(cat)
        for k, btn in self._cat_btns.items():
            if k == cat:
                btn.configure(
                    fg_color=self._theme.get("accent", "#4a9eff"),
                    text_color="white",
                )
            else:
                btn.configure(
                    fg_color=self._theme.get("surface", "#1e1e1e"),
                    text_color=self._theme.get("text_muted", "#555555"),
                )
        self._filter_library()

    # ══════════════════════════════════════════════════════════
    # SETTINGS TAB
    # ══════════════════════════════════════════════════════════

    def _browse_workspace(self) -> None:
        folder = filedialog.askdirectory(
            title="Select agent workspace folder",
            initialdir=self._workspace_path.get(),
        )
        if folder:
            self._workspace_path.set(folder)
            # Persist so the choice survives app restarts
            try:
                cfg = get_config()
                cfg.set("workspace.default_directory", folder)
            except Exception:
                pass

    def _browse_agents_folder(self) -> None:
        folder = filedialog.askdirectory(
            title="Select agents folder (where .yaml files live)",
            initialdir=str(self._arena.get_agents_dir()),
        )
        if folder:
            self._agents_dir_var.set(folder)
            self._arena = AgentArena(self._llm, agents_dir=Path(folder))
            self._load_my_agents()

    def _open_in_explorer(self, path: str) -> None:
        import subprocess, sys
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", path])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════
    # ARENA RUN LOGIC
    # ══════════════════════════════════════════════════════════

    def start_with_topic(self, topic: str) -> None:
        """Called externally (e.g. main_window) with a topic string."""
        self._topic_entry.delete(0, "end")
        self._topic_entry.insert(0, topic)
        self._start_arena(topic)

    def _toggle_loop(self) -> None:
        """Toggle continuous auto-training loop mode."""
        self._loop_mode = not self._loop_mode
        t = self._theme
        if self._loop_mode:
            self._loop_btn.configure(
                fg_color=t.get("warning", "#ff9800"),
                text_color="white",
                text="🔁 Loop ON",
            )
            self._run_count_lbl.configure(text="Run 0")
        else:
            self._loop_btn.configure(
                fg_color=t.get("surface", "#1e1e1e"),
                text_color=t.get("text_muted", "#555555"),
                text="🔁 Loop",
            )
            self._run_count_lbl.configure(text="")
            self._arena.stop()

    def _start_arena(self, topic: str | None = None) -> None:
        if self._running:
            return
        if topic is None:
            # Read from the built-in topic entry box
            topic = self._topic_entry.get().strip()
        if not topic:
            self._set_status("⚠ Enter a topic first")
            return
        # Remember topic for loop restarts
        self._loop_topic = topic

        # Collect enabled agents
        all_agents = self._arena._agents
        active = [a for a in all_agents if self._enabled_vars.get(a.name, tk.BooleanVar(value=True)).get()]
        if not active:
            self._set_status("⚠ No agents enabled — check the My Agents tab")
            return

        self._arena.set_agents(active)
        self._arena._max_rounds = int(self._rounds_var.get())
        self._arena._synthesize = self._synth_var.get()
        self._arena._order      = self._order_var.get()

        # Pass workspace to arena (will be injected into tool context)
        ws = self._workspace_path.get()
        self._arena._workspace = ws

        self._running    = True
        self._last_round = 0
        self._clear_feed()
        self._set_synth_text("Waiting for agents to finish…")

        self._start_btn.grid_remove()
        self._stop_btn.grid(row=0, column=2, padx=(4, 4), pady=6)
        self._set_status(f"Arena running — topic: {topic[:50]}…")

        def run():
            synth_buf = ""
            try:
                for event in self._arena.run(topic):
                    etype, data = event["type"], event["data"]
                    if etype == "arena_turn":
                        self.after(0, self._add_turn,
                                   data["icon"], data["name"], data["color"],
                                   data["message"], data["round"])
                    elif etype == "status":
                        self.after(0, self._set_status, data)
                    elif etype == "token":
                        synth_buf += data
                        self.after(0, self._set_synth_text, synth_buf + "▋")
                    elif etype == "final":
                        synth_buf = data
                        self.after(0, self._set_synth_text, synth_buf)
                        if self._on_synth:
                            self.after(0, self._on_synth, synth_buf)
                    elif etype == "error":
                        self.after(0, self._add_error, data)
            except Exception as exc:
                self.after(0, self._add_error, str(exc))
            finally:
                self._running = False
                self._loop_run_count += 1
                if self._loop_mode:
                    # Update run counter and auto-restart after a short pause
                    run_n = self._loop_run_count
                    self.after(0, lambda n=run_n: self._run_count_lbl.configure(
                        text=f"Run {n}"
                    ))
                    self.after(0, self._set_status,
                               f"Loop run #{self._loop_run_count} complete — restarting…")
                    # Restart after 3 seconds (gives UI time to render)
                    self.after(3000, lambda: self._start_arena(self._loop_topic)
                               if self._loop_mode else None)
                else:
                    self.after(0, self._restore_start_btn)
                    self.after(0, self._set_status, "Arena complete — ready for next topic")

        self._arena_thread = threading.Thread(target=run, daemon=True)
        self._arena_thread.start()

    def _stop_arena(self) -> None:
        self._arena.stop()

    def _restore_start_btn(self) -> None:
        self._stop_btn.grid_remove()
        if not self._loop_mode:
            self._start_btn.grid(row=0, column=2, padx=(4, 4), pady=6)

    # ══════════════════════════════════════════════════════════
    # FEED RENDERING
    # ══════════════════════════════════════════════════════════

    def _clear_feed(self) -> None:
        for w in self._feed.winfo_children():
            w.destroy()
        self._feed_row = 0
        self._last_round = 0

    def _add_turn(self, icon, name, color, message, round_num) -> None:
        t = self._theme
        if round_num != self._last_round:
            self._last_round = round_num
            ctk.CTkLabel(
                self._feed,
                text=f"  ── Round {round_num} ──────────────────────────",
                font=(FONTS["family"], FONTS["size_xs"]),
                text_color=t.get("text_muted", "#555555"),
                anchor="w",
            ).grid(row=self._feed_row, column=0, sticky="ew", padx=8, pady=(10, 2))
            self._feed_row += 1

        card = ctk.CTkFrame(self._feed, fg_color=t.get("surface", "#1e1e1e"), corner_radius=10)
        card.grid(row=self._feed_row, column=0, sticky="ew", padx=8, pady=3)
        card.grid_columnconfigure(1, weight=1)
        self._feed_row += 1

        ctk.CTkFrame(card, fg_color=color, width=4, corner_radius=0
                     ).grid(row=0, column=0, rowspan=2, sticky="ns")

        ctk.CTkLabel(
            card,
            text=f"{icon}  {name}",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=color, anchor="w",
        ).grid(row=0, column=1, padx=(10, 8), pady=(8, 2), sticky="w")

        chars_per_line = 80
        total_lines = sum(
            max(1, (len(ln) + chars_per_line - 1) // chars_per_line)
            for ln in message.split("\n")
        )
        height = min(max(total_lines, 2), 30) * 21 + 12

        tb = ctk.CTkTextbox(
            card,
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            wrap="word", border_width=0,
            height=height,
            activate_scrollbars=total_lines > 30,
        )
        tb.insert("1.0", message)
        tb.configure(state="disabled")
        tb.grid(row=1, column=1, padx=(10, 8), pady=(0, 8), sticky="ew")

        self._feed.after(50, lambda: self._feed._parent_canvas.yview_moveto(1.0))

    def _add_error(self, msg: str) -> None:
        ctk.CTkLabel(
            self._feed,
            text=f"⚠  {msg}",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_error", "#f08080"),
            anchor="w", wraplength=480,
        ).grid(row=self._feed_row, column=0, sticky="ew", padx=12, pady=4)
        self._feed_row += 1

    def _set_synth_text(self, text: str) -> None:
        self._synth_box.configure(state="normal")
        self._synth_box.delete("1.0", "end")
        self._synth_box.insert("1.0", text)
        self._synth_box.configure(state="disabled")

    def _set_status(self, text: str) -> None:
        self._status_lbl.configure(text=text)
