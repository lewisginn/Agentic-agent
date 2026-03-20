"""
main_window.py
──────────────
Claude Desktop-style left-nav layout.

Layout:
  ┌──────┬──────────────────────────────────────────────────────┐
  │      │  Header bar                                          │
  │ Nav  ├──────────────────────────────────────────────────────┤
  │      │                                                      │
  │ 💬   │  Content area (one tab visible at a time)           │
  │ 🏟   │                                                      │
  │ 📁   │  Chat tab:      Sessions sidebar | Chat + input      │
  │      │  Arena tab:     Arena view (full-width)              │
  │ ──   │  Workspace tab: File tree | Chat + input             │
  │ ⚙️   │                                                      │
  └──────┴──────────────────────────────────────────────────────┘
  │  Status bar                                                  │
  └──────────────────────────────────────────────────────────────┘

Threading:
  • GUI on main tkinter thread
  • Agent loop in daemon thread → posts events via .after()
  • Token streaming via .after(0, …)
"""

from __future__ import annotations

import logging
import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk

from config import get_config
from core.agent_loop import AgentLoop
from core.autonomous_mode import AutonomousAgent
from core.multi_agent import MultiAgentSession, ROLE_PRESETS, DEFAULT_PRESET
from core.llm_client import LLMClient, LLMConnectionError
from core.memory import ConversationMemory
from core.tools.file_tools import register_file_tools
from core.tools.terminal_tools import register_terminal_tools
from core.tools.web_tools import register_web_tools
from core.tools.self_modify_tools import register_self_modify_tools
from core.tools.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# ── Optional tool plugins ─────────────────────────────────────
def _load_tool_plugins(registry: ToolRegistry) -> None:
    for mod_name in ["core.tools.windows_tools", "core.tools.document_tools"]:
        try:
            import importlib
            importlib.import_module(mod_name)
            logger.debug("Loaded tool plugin: %s", mod_name)
        except Exception as exc:
            logger.debug("Tool plugin %s skipped: %s", mod_name, exc)

from gui.assets.styles import DARK, LIGHT, FONTS, LAYOUT
from gui.components.chat_view import (
    ChatView, TYPE_USER, TYPE_AGENT, TYPE_TOOL, TYPE_THINK, TYPE_ERROR
)
from gui.components.arena_view import ArenaView
from gui.components.multi_agent_view import MultiAgentView
from gui.components.plan_view import PlanView
from gui.components.sidebar import Sidebar
from gui.components.status_bar import StatusBar
from gui.components.workspace_view import WorkspaceView
from rag.ingestion import ingest_file
from rag.retriever import RAGRetriever
from rag.vector_store import VectorStore


def _get_theme(name: str) -> dict:
    return DARK if name != "light" else LIGHT


# ── Nav tab definitions ───────────────────────────────────────
_TABS = [
    ("chat",      "💬",  "Chat"),
    ("arena",     "🏟",  "Arena"),
    ("workspace", "📁",  "Workspace"),
]


class MainWindow(ctk.CTk):
    """Root application window — orchestrates all subsystems."""

    def __init__(self) -> None:
        super().__init__()
        self._cfg   = get_config()
        theme_name  = self._cfg.get("app.theme", "dark")
        self._theme = _get_theme(theme_name)

        ctk.set_appearance_mode(theme_name)
        ctk.set_default_color_theme("blue")

        self._setup_window()

        # Show a "loading" splash immediately so the window is interactive
        # before the heavy backend + UI build runs.
        self._loading_frame = ctk.CTkFrame(
            self, fg_color=self._theme["bg_app"], corner_radius=0
        )
        self._loading_frame.place(relx=0, rely=0, relwidth=1, relheight=1)
        ctk.CTkLabel(
            self._loading_frame,
            text="⬡  LocalAgent",
            font=(FONTS["family"], 28, "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
        ).place(relx=0.5, rely=0.44, anchor="center")
        ctk.CTkLabel(
            self._loading_frame,
            text="Starting up…",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        ).place(relx=0.5, rely=0.52, anchor="center")

        # Defer heavy work to AFTER the event loop starts (prevents "Not
        # Responding" on Windows while importing / building hundreds of widgets)
        self.after(20, self._deferred_init)

    # ── Deferred init ──────────────────────────────────────────

    def _deferred_init(self) -> None:
        """
        Runs AFTER mainloop() starts (via after()), so the window is already
        responsive when we do the expensive work.
        """
        self._init_backend()
        self._build_ui()
        self._start_connection_check()
        self._cfg.on_change("app.theme", self._on_theme_change)
        # Remove the loading splash
        try:
            self._loading_frame.destroy()
        except Exception:
            pass

    # ── Window setup ──────────────────────────────────────────

    def _setup_window(self) -> None:
        app_name = self._cfg.get("app.name", "LocalAgent")
        self.title(app_name)
        w = self._cfg.get("app.window_width",  1280)
        h = self._cfg.get("app.window_height", 800)
        self.geometry(f"{w}x{h}")
        self.minsize(820, 600)
        self.configure(fg_color=self._theme["bg_app"])

    # ── Backend init ──────────────────────────────────────────

    def _init_backend(self) -> None:
        logger.info("Initialising backend…")
        self._tools = ToolRegistry()
        register_file_tools(self._tools)
        register_terminal_tools(self._tools)
        register_web_tools(self._tools)
        register_self_modify_tools(self._tools)
        _load_tool_plugins(self._tools)

        self._llm    = LLMClient()
        self._memory = ConversationMemory()

        # VectorStore init can take ~1 s (ChromaDB / sentence-transformers).
        # Start it in a background thread so it never blocks the event loop.
        self._vector_store = None
        self._retriever    = None
        threading.Thread(target=self._init_rag_async, daemon=True).start()

        self._agent: AgentLoop | AutonomousAgent | MultiAgentSession | None = None
        self._agent_thread:   threading.Thread | None = None
        self._ws_agent:       AgentLoop | None = None
        self._ws_agent_thread: threading.Thread | None = None

        self._is_generating    = False
        self._ws_is_generating = False
        self._autonomous_mode  = False
        self._duo_mode         = False
        self._duo_preset       = DEFAULT_PRESET

    def _init_rag_async(self) -> None:
        """Initialise ChromaDB / RAG in a background thread."""
        try:
            vs  = VectorStore()
            ret = RAGRetriever(vs)
            self.after(0, self._on_rag_ready, vs, ret)
        except Exception as exc:
            logger.warning("RAG async init failed (non-critical): %s", exc)

    def _on_rag_ready(self, vs: VectorStore, ret: RAGRetriever) -> None:
        """Called on the main thread once RAG is ready."""
        self._vector_store = vs
        self._retriever    = ret
        # Update agent with retriever if one is running
        if hasattr(self, "_agent") and hasattr(self._agent, "_rag"):
            self._agent._rag = ret
        # Refresh sidebar RAG count
        self.after(100, self._refresh_sidebar)

    # ─────────────────────────────────────────────────────────
    # UI Build
    # ─────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        logger.info("_build_ui: start")
        # 3-row grid: header | content | status
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)
        # 2-col grid: nav | content
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)

        # Header
        self._header = self._build_header()
        self._header.grid(row=0, column=0, columnspan=2, sticky="ew")

        # Left nav bar
        self._nav_bar = self._build_nav_bar()
        self._nav_bar.grid(row=1, column=0, sticky="ns")

        # Content container (tabs live here)
        self._content = ctk.CTkFrame(
            self, fg_color=self._theme["bg_main"], corner_radius=0
        )
        self._content.grid(row=1, column=1, sticky="nsew")
        self._content.grid_rowconfigure(0, weight=1)
        self._content.grid_columnconfigure(0, weight=1)

        # Status bar
        self._status = StatusBar(self, theme=self._theme)
        self._status.grid(row=2, column=0, columnspan=2, sticky="ew")

        # Build tab frames — each tab is isolated so one failure can't freeze the app
        self._tab_frames: dict[str, ctk.CTkFrame] = {}
        self._active_tab: str | None = None

        for builder, name in [
            (self._build_chat_tab,      "chat"),
            (self._build_arena_tab,     "arena"),
            (self._build_workspace_tab, "workspace"),
        ]:
            try:
                builder()
            except Exception as exc:
                logger.exception("Tab '%s' failed to build: %s", name, exc)
                # Add a safe fallback frame so the tab still exists
                fallback = ctk.CTkFrame(
                    self._content, fg_color=self._theme["bg_main"], corner_radius=0
                )
                ctk.CTkLabel(
                    fallback,
                    text=f"⚠  {name.title()} tab failed to load\n\n{exc}",
                    font=(FONTS["family"], FONTS["size_sm"]),
                    text_color=self._theme.get("danger", "#e53935"),
                    justify="center",
                ).place(relx=0.5, rely=0.5, anchor="center")
                self._tab_frames[name] = fallback

        # Default: Chat tab
        self._switch_tab("chat")
        logger.info("_build_ui: complete")

    # ── Header ────────────────────────────────────────────────

    def _build_header(self) -> ctk.CTkFrame:
        t = self._theme
        hdr = ctk.CTkFrame(
            self,
            height=LAYOUT["header_height"],
            fg_color=t["bg_header"],
            corner_radius=0,
        )
        hdr.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            hdr,
            text="⬡  LocalAgent",
            font=(FONTS["family"], FONTS["size_lg"], "bold"),
            text_color=t["accent"],
        ).grid(row=0, column=0, padx=16, pady=0, sticky="w")

        self._conn_label = ctk.CTkLabel(
            hdr,
            text="● Connecting…",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=t["status_idle"],
        )
        self._conn_label.grid(row=0, column=2, padx=16, pady=0, sticky="e")
        return hdr

    # ── Left nav bar ──────────────────────────────────────────

    def _build_nav_bar(self) -> ctk.CTkFrame:
        t = self._theme
        nav = ctk.CTkFrame(
            self,
            fg_color=t.get("bg_sidebar", "#141414"),
            corner_radius=0,
            width=68,
        )
        nav.grid_propagate(False)
        nav.grid_columnconfigure(0, weight=1)
        # row 10 = spacer pushes settings to bottom
        nav.grid_rowconfigure(10, weight=1)

        self._nav_btns: dict[str, ctk.CTkButton] = {}

        for i, (tab_id, icon, label) in enumerate(_TABS):
            btn = ctk.CTkButton(
                nav,
                text=f"{icon}\n{label}",
                width=60, height=56,
                fg_color="transparent",
                hover_color=t.get("surface_hover", "#252525"),
                text_color=t.get("text_muted", "#555555"),
                font=(FONTS["family"], FONTS["size_xs"]),
                corner_radius=8,
                command=lambda tid=tab_id: self._switch_tab(tid),
            )
            btn.grid(row=i, column=0, padx=4, pady=3)
            self._nav_btns[tab_id] = btn

        # Settings button pinned to bottom
        ctk.CTkButton(
            nav,
            text="⚙️\nSettings",
            width=60, height=56,
            fg_color="transparent",
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_muted", "#555555"),
            font=(FONTS["family"], FONTS["size_xs"]),
            corner_radius=8,
            command=self._open_settings,
        ).grid(row=11, column=0, padx=4, pady=(0, 8), sticky="s")

        return nav

    def _switch_tab(self, tab_id: str) -> None:
        t = self._theme
        # Highlight active nav button
        for tid, btn in self._nav_btns.items():
            if tid == tab_id:
                btn.configure(
                    fg_color=t.get("surface", "#1e1e1e"),
                    text_color=t.get("accent", "#4a9eff"),
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    text_color=t.get("text_muted", "#555555"),
                )
        # Hide current tab, show new one
        if self._active_tab and self._active_tab in self._tab_frames:
            self._tab_frames[self._active_tab].grid_remove()
        if tab_id in self._tab_frames:
            self._tab_frames[tab_id].grid(row=0, column=0, sticky="nsew")
        self._active_tab = tab_id

    # ── Chat tab ──────────────────────────────────────────────

    def _build_chat_tab(self) -> None:
        t = self._theme
        frame = ctk.CTkFrame(self._content, fg_color=t["bg_main"], corner_radius=0)
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=0)
        frame.grid_columnconfigure(1, weight=1)

        # Sessions sidebar
        self._sidebar = Sidebar(
            frame,
            theme=t,
            on_new_chat=self._new_chat,
            on_session_select=self._load_session,
            on_settings=self._open_settings,
            on_rag_manage=self._open_rag_manager,
            on_train=self._open_training_panel,
            on_loss_curve=self._open_loss_curve,
            on_harvest=self._open_harvest_monitor,
            on_wizard=self._open_readiness_wizard,
            on_data_dashboard=self._open_data_dashboard,
        )
        self._sidebar.grid(row=0, column=0, sticky="ns")
        self._refresh_sidebar()

        # Chat area (right side of chat tab)
        chat_area = ctk.CTkFrame(frame, fg_color=t["bg_main"], corner_radius=0)
        chat_area.grid(row=0, column=1, sticky="nsew")
        chat_area.grid_rowconfigure(1, weight=1)   # row 0 = plan (optional), 1 = chat
        chat_area.grid_columnconfigure(0, weight=1)

        # Plan view (autonomous mode — hidden by default)
        self._plan_view = PlanView(chat_area, theme=t)
        # Not gridded until autonomous mode is activated

        # Duo multi-agent view (hidden by default)
        self._duo_view = MultiAgentView(chat_area, theme=t)
        # Not gridded until duo mode is activated

        # Chat messages
        self._chat = ChatView(
            chat_area,
            theme=t,
            on_file_drop=self._handle_file_drop,
        )
        self._chat.grid(row=1, column=0, sticky="nsew")

        # Input area
        self._input_area = self._build_input_area(chat_area)
        self._input_area.grid(row=2, column=0, sticky="ew")

        self._tab_frames["chat"] = frame
        self._show_welcome()

    # ── Arena tab ─────────────────────────────────────────────

    def _build_arena_tab(self) -> None:
        t = self._theme
        frame = ctk.CTkFrame(self._content, fg_color=t["bg_main"], corner_radius=0)
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        self._arena_view = ArenaView(
            frame,
            theme=t,
            llm_client=self._llm,
            on_synthesis=lambda text: None,   # Arena handles its own output
        )
        self._arena_view.grid(row=0, column=0, sticky="nsew")

        self._tab_frames["arena"] = frame

    # ── Workspace tab ─────────────────────────────────────────

    def _build_workspace_tab(self) -> None:
        t = self._theme
        frame = ctk.CTkFrame(self._content, fg_color=t["bg_main"], corner_radius=0)
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        # WorkspaceView owns the file tree and the right panel
        self._workspace_view = WorkspaceView(
            frame,
            theme=t,
            on_send=self._workspace_send,
        )
        self._workspace_view.grid(row=0, column=0, sticky="nsew")

        # Attach a dedicated chat + input into workspace's right panel
        self._ws_chat = ChatView(
            self._workspace_view._right,
            theme=t,
            on_file_drop=self._handle_file_drop,
        )
        self._ws_input = self._build_ws_input_area(self._workspace_view._right)
        self._workspace_view.attach_chat(self._ws_chat, self._ws_input)

        self._ws_chat.add_message(
            "📁 **Workspace** — open a folder, select files, then ask me anything about them.\n\n"
            "Selected files are included automatically as context in every message.",
            TYPE_AGENT,
        )

        self._tab_frames["workspace"] = frame

    # ── Input area (Chat tab) ─────────────────────────────────

    def _build_input_area(self, parent) -> ctk.CTkFrame:
        t = self._theme
        frame = ctk.CTkFrame(
            parent,
            fg_color=t["bg_input"],
            corner_radius=0,
            border_width=1,
            border_color=t["border"],
        )
        frame.grid_columnconfigure(0, weight=1)

        # Text box
        self._input_box = ctk.CTkTextbox(
            frame,
            height=LAYOUT["input_height"] - 36,
            fg_color=t["bg_input"],
            text_color=t["text_primary"],
            font=(FONTS["family"], FONTS["size_base"]),
            border_width=0,
            wrap="word",
        )
        self._input_box.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 0))
        self._input_box.bind("<Return>",        self._on_enter)
        self._input_box.bind("<Shift-Return>",  lambda e: None)
        self._input_box.bind("<Control-Return>", self._on_enter)

        # Toolbar row
        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 6))

        ctk.CTkButton(
            toolbar, text="📎", width=32, height=28,
            fg_color="transparent",
            hover_color=t["surface_hover"],
            font=(FONTS["family"], FONTS["size_md"]),
            command=self._attach_file,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            toolbar, text="🗑", width=32, height=28,
            fg_color="transparent",
            hover_color=t["surface_hover"],
            font=(FONTS["family"], FONTS["size_md"]),
            command=self._new_chat,
        ).pack(side="left", padx=2)

        # ⚡ Autonomous mode toggle
        self._auto_btn = ctk.CTkButton(
            toolbar, text="⚡ Auto", width=76, height=28,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_muted", "#555555"),
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            corner_radius=14,
            command=self._toggle_autonomous,
        )
        self._auto_btn.pack(side="left", padx=(8, 2))

        # 🤖 Duo mode toggle
        self._duo_btn = ctk.CTkButton(
            toolbar, text="🤖 Duo", width=72, height=28,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_muted", "#555555"),
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            corner_radius=14,
            command=self._toggle_duo,
        )
        self._duo_btn.pack(side="left", padx=2)

        # Char counter
        self._char_count = ctk.CTkLabel(
            toolbar, text="",
            font=(FONTS["family_mono"], FONTS["size_xs"]),
            text_color=t["text_muted"],
        )
        self._char_count.pack(side="left", padx=8)
        self._input_box.bind("<KeyRelease>", self._update_char_count)

        # Send button
        self._send_btn = ctk.CTkButton(
            toolbar, text="Send  ⏎", width=100, height=28,
            fg_color=t["accent"],
            hover_color=t["accent_hover"],
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._send_message,
        )
        self._send_btn.pack(side="right", padx=4)

        # Stop button (shown during generation)
        self._stop_btn = ctk.CTkButton(
            toolbar, text="⏹ Stop", width=80, height=28,
            fg_color=t["danger"],
            hover_color=t.get("danger_hover", "#c62828"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._stop_generation,
        )

        return frame

    # ── Input area (Workspace tab) ────────────────────────────

    def _build_ws_input_area(self, parent) -> ctk.CTkFrame:
        t = self._theme
        frame = ctk.CTkFrame(
            parent,
            fg_color=t["bg_input"],
            corner_radius=0,
            border_width=1,
            border_color=t["border"],
        )
        frame.grid_columnconfigure(0, weight=1)

        self._ws_input_box = ctk.CTkTextbox(
            frame,
            height=LAYOUT["input_height"] - 36,
            fg_color=t["bg_input"],
            text_color=t["text_primary"],
            font=(FONTS["family"], FONTS["size_base"]),
            border_width=0,
            wrap="word",
        )
        self._ws_input_box.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 0))
        self._ws_input_box.bind("<Return>",       self._ws_on_enter)
        self._ws_input_box.bind("<Shift-Return>", lambda e: None)

        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 6))

        ctk.CTkButton(
            toolbar, text="🗑", width=32, height=28,
            fg_color="transparent",
            hover_color=t["surface_hover"],
            font=(FONTS["family"], FONTS["size_md"]),
            command=self._ws_new_chat,
        ).pack(side="left", padx=2)

        self._ws_char_count = ctk.CTkLabel(
            toolbar, text="",
            font=(FONTS["family_mono"], FONTS["size_xs"]),
            text_color=t["text_muted"],
        )
        self._ws_char_count.pack(side="left", padx=8)
        self._ws_input_box.bind("<KeyRelease>", self._update_ws_char_count)

        self._ws_send_btn = ctk.CTkButton(
            toolbar, text="Send  ⏎", width=100, height=28,
            fg_color=t["accent"],
            hover_color=t["accent_hover"],
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._ws_send_message,
        )
        self._ws_send_btn.pack(side="right", padx=4)

        self._ws_stop_btn = ctk.CTkButton(
            toolbar, text="⏹ Stop", width=80, height=28,
            fg_color=t["danger"],
            hover_color=t.get("danger_hover", "#c62828"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._ws_stop_generation,
        )

        return frame

    # ─────────────────────────────────────────────────────────
    # Chat Tab — send / agent routing
    # ─────────────────────────────────────────────────────────

    def _on_enter(self, event) -> str:
        if event.state & 0x1:
            return
        self._send_message()
        return "break"

    def _send_message(self) -> None:
        if self._is_generating:
            return
        text = self._input_box.get("1.0", "end").strip()
        if not text:
            return
        self._input_box.delete("1.0", "end")
        self._update_char_count(None)

        self._chat.add_message(text, TYPE_USER)
        self._status.reset_tokens()
        self._start_agent(text)

    def _toggle_autonomous(self) -> None:
        self._autonomous_mode = not self._autonomous_mode
        t = self._theme
        if self._autonomous_mode:
            if self._duo_mode:
                self._toggle_duo()
            self._auto_btn.configure(
                fg_color=t.get("accent", "#4a9eff"),
                text_color="white",
                text="⚡ Auto  ON",
            )
            self._plan_view.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 0))
            self._plan_view.set_summary("Give me a multi-step goal to plan & execute.")
        else:
            self._auto_btn.configure(
                fg_color=t.get("surface", "#1e1e1e"),
                text_color=t.get("text_muted", "#555555"),
                text="⚡ Auto",
            )
            self._plan_view.grid_remove()
            self._plan_view.clear()

    def _toggle_duo(self) -> None:
        self._duo_mode = not self._duo_mode
        t = self._theme
        if self._duo_mode:
            if self._autonomous_mode:
                self._toggle_autonomous()
            self._duo_btn.configure(
                fg_color=t.get("success", "#4caf50"),
                text_color="white",
                text="🤖 Duo  ON",
            )
            self._chat.grid_remove()
            self._duo_view.grid(row=1, column=0, sticky="nsew")
            preset_label = ROLE_PRESETS.get(self._duo_preset, {}).get("label", "Collaboration")
            self._status.set_status(f"Duo mode: {preset_label}")
        else:
            self._duo_btn.configure(
                fg_color=t.get("surface", "#1e1e1e"),
                text_color=t.get("text_muted", "#555555"),
                text="🤖 Duo",
            )
            self._duo_view.grid_remove()
            self._duo_view.clear()
            self._chat.grid(row=1, column=0, sticky="nsew")
            self._status.set_status("Ready")

    def _start_agent(self, user_message: str) -> None:
        self._is_generating = True
        self._send_btn.pack_forget()
        self._stop_btn.pack(side="right", padx=4)

        if self._duo_mode:
            self._agent = MultiAgentSession(
                llm_client=self._llm,
                preset=self._duo_preset,
                max_rounds=self._cfg.get("agent.duo_rounds", 3),
                synthesize=True,
            )
            preset_info = ROLE_PRESETS.get(self._duo_preset, {})
            self._duo_view.set_agent_names(
                preset_info.get("agent_a_name", "Agent A"),
                preset_info.get("agent_b_name", "Agent B"),
            )
            self._duo_view.clear()
            self._chat.start_stream(TYPE_AGENT)

            def run_duo():
                try:
                    for event in self._agent.run(user_message):
                        etype, data = event["type"], event["data"]
                        if etype == "status":
                            self._status.set_status(data)
                        elif etype == "agent_turn":
                            self.after(0, lambda d=data: self._duo_view.add_message(
                                agent=d["agent"], name=d["name"],
                                message=d["message"], round_num=d.get("round", 0),
                            ))
                        elif etype == "token":
                            self._chat.append_stream_token(data)
                            self._status.add_tokens(1)
                        elif etype == "error":
                            self._chat.end_stream()
                            self.after(0, lambda d=data: self._chat.add_message(
                                f"Error: {d}", TYPE_ERROR
                            ))
                            self._chat.start_stream(TYPE_AGENT)
                except LLMConnectionError as exc:
                    self._chat.end_stream()
                    self.after(0, lambda: self._chat.add_message(
                        f"⚠ Cannot reach Ollama.\n\n{exc}", TYPE_ERROR
                    ))
                except Exception as exc:
                    logger.exception("Duo agent error: %s", exc)
                    self._chat.end_stream()
                    self.after(0, lambda: self._chat.add_message(
                        f"Unexpected error: {exc}", TYPE_ERROR
                    ))
                finally:
                    self.after(0, self._on_generation_complete)
                    try:
                        self._memory.save()
                        self.after(50, self._refresh_sidebar)
                    except Exception:
                        pass

            self._agent_thread = threading.Thread(target=run_duo, daemon=True)
            self._agent_thread.start()
            return

        # Normal / Autonomous
        common = dict(
            tool_registry=self._tools,
            llm_client=self._llm,
            memory=self._memory,
            rag_retriever=self._retriever,
        )
        self._agent = AutonomousAgent(**common) if self._autonomous_mode else AgentLoop(**common)
        self._chat.start_stream(TYPE_AGENT)

        def run():
            try:
                for event in self._agent.run(user_message):
                    etype, data = event["type"], event["data"]
                    if etype == "status":
                        self._status.set_status(data)
                    elif etype == "plan":
                        self.after(0, self._plan_view.set_plan, data)
                    elif etype == "plan_step":
                        self.after(0, self._plan_view.update_step,
                                   data["id"], data["status"])
                    elif etype == "token":
                        self._chat.append_stream_token(data)
                        self._status.add_tokens(1)
                    elif etype == "tool_call":
                        name = data.get("name", "?")
                        self._status.set_status(f"Calling tool: {name}…")
                    elif etype == "tool_result":
                        name   = data.get("name", "?")
                        output = data.get("output", "")
                        self._chat.end_stream()
                        self._chat.add_message(
                            f"Tool `{name}` returned:\n{output[:1500]}", TYPE_TOOL
                        )
                        self._chat.start_stream(TYPE_AGENT)
                    elif etype == "error":
                        self._chat.end_stream()
                        self._chat.add_message(f"Error: {data}", TYPE_ERROR)
                        self._chat.start_stream(TYPE_AGENT)
            except LLMConnectionError as exc:
                self._chat.end_stream()
                self.after(0, lambda: self._chat.add_message(
                    f"⚠ Cannot reach Ollama.\n\n{exc}\n\nStart Ollama: `ollama serve`",
                    TYPE_ERROR,
                ))
            except Exception as exc:
                logger.exception("Agent thread exception: %s", exc)
                self._chat.end_stream()
                self.after(0, lambda: self._chat.add_message(
                    f"Unexpected error: {exc}", TYPE_ERROR
                ))
            finally:
                self.after(0, self._on_generation_complete)
                try:
                    self._memory.save()
                    self.after(50, self._refresh_sidebar)
                except Exception:
                    pass

        self._agent_thread = threading.Thread(target=run, daemon=True)
        self._agent_thread.start()

    def _on_generation_complete(self) -> None:
        self._is_generating = False
        self._chat.end_stream()
        self._status.set_status("Ready")
        self._stop_btn.pack_forget()
        self._send_btn.pack(side="right", padx=4)

    def _stop_generation(self) -> None:
        if self._agent:
            self._agent.stop()

    # ─────────────────────────────────────────────────────────
    # Workspace Tab — send / agent routing
    # ─────────────────────────────────────────────────────────

    def _workspace_send(self, message: str, file_contexts: list[dict]) -> None:
        """Called by WorkspaceView when user hits Send (provides file contexts)."""
        # This is a trampoline — the actual send is handled by _ws_send_message
        # WorkspaceView calls on_send but we also support direct input_box path
        pass   # handled via _ws_send_message below

    def _ws_on_enter(self, event) -> str:
        if event.state & 0x1:
            return
        self._ws_send_message()
        return "break"

    def _ws_send_message(self) -> None:
        if self._ws_is_generating:
            return
        text = self._ws_input_box.get("1.0", "end").strip()
        if not text:
            return
        self._ws_input_box.delete("1.0", "end")
        self._update_ws_char_count(None)

        self._ws_chat.add_message(text, TYPE_USER)
        self._status.reset_tokens()
        self._start_ws_agent(text)

    def _start_ws_agent(self, user_message: str) -> None:
        self._ws_is_generating = True
        self._ws_send_btn.pack_forget()
        self._ws_stop_btn.pack(side="right", padx=4)

        # Gather file contexts from workspace tree
        file_contexts = self._workspace_view.get_selected_contexts()
        folder_summary = self._workspace_view.get_folder_summary()

        # Build a system message that includes file contents
        file_section = ""
        if file_contexts:
            file_section = "\n\n## Selected Files\n"
            for fc in file_contexts:
                file_section += f"\n### {fc['name']}\n```\n{fc['content']}\n```\n"

        workspace_system = (
            f"{folder_summary}\n{file_section}\n"
            "Answer questions about these files, or help with tasks related to them."
        ).strip()

        # Use a fresh memory per workspace chat (separate from main chat)
        ws_memory = ConversationMemory()

        self._ws_agent = AgentLoop(
            tool_registry=self._tools,
            llm_client=self._llm,
            memory=ws_memory,
            rag_retriever=self._retriever,
            system_override=workspace_system if workspace_system.strip() else None,
        )
        self._ws_chat.start_stream(TYPE_AGENT)

        def run():
            try:
                for event in self._ws_agent.run(user_message):
                    etype, data = event["type"], event["data"]
                    if etype == "status":
                        self._status.set_status(data)
                    elif etype == "token":
                        self._ws_chat.append_stream_token(data)
                        self._status.add_tokens(1)
                    elif etype == "tool_call":
                        self._status.set_status(f"Tool: {data.get('name', '?')}…")
                    elif etype == "tool_result":
                        name   = data.get("name", "?")
                        output = data.get("output", "")
                        self._ws_chat.end_stream()
                        self._ws_chat.add_message(
                            f"Tool `{name}` returned:\n{output[:1500]}", TYPE_TOOL
                        )
                        self._ws_chat.start_stream(TYPE_AGENT)
                    elif etype == "error":
                        self._ws_chat.end_stream()
                        self._ws_chat.add_message(f"Error: {data}", TYPE_ERROR)
                        self._ws_chat.start_stream(TYPE_AGENT)
            except LLMConnectionError as exc:
                self._ws_chat.end_stream()
                self.after(0, lambda: self._ws_chat.add_message(
                    f"⚠ Cannot reach Ollama.\n\n{exc}", TYPE_ERROR
                ))
            except Exception as exc:
                logger.exception("Workspace agent error: %s", exc)
                self._ws_chat.end_stream()
                self.after(0, lambda: self._ws_chat.add_message(
                    f"Unexpected error: {exc}", TYPE_ERROR
                ))
            finally:
                self.after(0, self._on_ws_generation_complete)

        self._ws_agent_thread = threading.Thread(target=run, daemon=True)
        self._ws_agent_thread.start()

    def _on_ws_generation_complete(self) -> None:
        self._ws_is_generating = False
        self._ws_chat.end_stream()
        self._status.set_status("Ready")
        self._ws_stop_btn.pack_forget()
        self._ws_send_btn.pack(side="right", padx=4)

    def _ws_stop_generation(self) -> None:
        if self._ws_agent:
            self._ws_agent.stop()

    def _ws_new_chat(self) -> None:
        if self._ws_is_generating:
            self._ws_stop_generation()
        self._ws_chat.clear()
        self._ws_chat.add_message(
            "📁 **Workspace** — open a folder, select files, then ask me anything about them.",
            TYPE_AGENT,
        )

    # ─────────────────────────────────────────────────────────
    # Session Management
    # ─────────────────────────────────────────────────────────

    def _new_chat(self) -> None:
        if self._is_generating:
            self._stop_generation()
        self._memory = ConversationMemory()
        self._chat.clear()
        self._agent = None
        self._show_welcome()
        self._status.set_status("New chat")
        self._status.reset_tokens()

    def _load_session(self, session: dict) -> None:
        try:
            self._memory = ConversationMemory.load(session["id"])
            self._chat.clear()
            for msg in self._memory.get_history():
                mtype = TYPE_USER if msg["role"] == "user" else TYPE_AGENT
                self._chat.add_message(msg["content"], mtype)
            # Switch to chat tab so the user sees the loaded session
            self._switch_tab("chat")
        except Exception as exc:
            logger.error("Load session failed: %s", exc)

    def _refresh_sidebar(self) -> None:
        sessions = ConversationMemory.list_sessions()
        self._sidebar.load_sessions(sessions)
        if self._vector_store:
            self._sidebar.load_rag_count(self._vector_store.doc_count)

    # ─────────────────────────────────────────────────────────
    # File handling / RAG
    # ─────────────────────────────────────────────────────────

    def _attach_file(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Attach file(s) to knowledge base",
            filetypes=[
                ("Supported files",
                 "*.txt *.md *.py *.js *.pdf *.docx *.json *.csv *.html"),
                ("All files", "*.*"),
            ],
        )
        if paths:
            self._ingest_files(list(paths))

    def _handle_file_drop(self, paths: list[str]) -> None:
        self._ingest_files(paths)

    def _ingest_files(self, paths: list[str]) -> None:
        if not self._vector_store:
            messagebox.showwarning(
                "RAG Unavailable",
                "ChromaDB / sentence-transformers not installed.\n"
                "Run: pip install chromadb sentence-transformers",
            )
            return

        def run():
            for path in paths:
                self._status.set_status(f"Indexing {Path(path).name}…")
                try:
                    result = ingest_file(
                        path, self._vector_store,
                        on_progress=lambda msg: self._status.set_status(msg),
                    )
                    if result["status"] == "ok":
                        self.after(0, lambda r=result: self._chat.add_message(
                            f"📚 Indexed **{Path(r['source']).name}** "
                            f"({r['chunks']} chunks added to knowledge base)",
                            "system",
                        ))
                    else:
                        self.after(0, lambda r=result: self._chat.add_message(
                            f"⚠ Could not index {Path(r['source']).name}: {r['message']}",
                            TYPE_ERROR,
                        ))
                except Exception as exc:
                    logger.error("Ingest error: %s", exc)
            self._status.set_status("Indexing complete")
            self.after(0, self._refresh_sidebar)

        threading.Thread(target=run, daemon=True).start()

    # ─────────────────────────────────────────────────────────
    # Settings / Panels
    # ─────────────────────────────────────────────────────────

    def _open_settings(self) -> None:
        from gui.components.settings_panel import SettingsPanel
        SettingsPanel(self, theme=self._theme, on_restart_needed=self._on_settings_saved)

    def _open_rag_manager(self) -> None:
        self._attach_file()

    def _open_training_panel(self) -> None:
        from gui.components.training_panel import TrainingPanel
        TrainingPanel(self, theme=self._theme)

    def _open_loss_curve(self) -> None:
        from gui.components.loss_curve_panel import LossCurvePanel
        LossCurvePanel(self, theme=self._theme)

    def _open_harvest_monitor(self) -> None:
        from gui.components.harvest_monitor import HarvestMonitor
        HarvestMonitor(self, theme=self._theme)

    def _open_readiness_wizard(self) -> None:
        from gui.components.readiness_wizard import ReadinessWizard
        from pathlib import Path
        ReadinessWizard(
            self,
            project_root=Path(__file__).parent.parent,
            on_launch=self._open_training_panel,
        )

    def _open_data_dashboard(self) -> None:
        from gui.components.data_dashboard import DataDashboard
        from pathlib import Path
        DataDashboard(
            self,
            project_root=Path(__file__).parent.parent,
        )

    def _on_settings_saved(self) -> None:
        self._llm._refresh_settings()
        self._status.set_model(self._cfg.get("llm.model", ""), True)

    # ─────────────────────────────────────────────────────────
    # Connection health check
    # ─────────────────────────────────────────────────────────

    def _start_connection_check(self) -> None:
        def check():
            while True:
                try:
                    connected = self._llm.is_available()
                    model     = self._cfg.get("llm.model", "")
                    if connected:
                        self.after(0, lambda: self._conn_label.configure(
                            text=f"● {model}",
                            text_color=self._theme["status_done"],
                        ))
                        self.after(0, lambda: self._status.set_model(model, True))
                    else:
                        self.after(0, lambda: self._conn_label.configure(
                            text="○ Ollama offline",
                            text_color=self._theme["status_error"],
                        ))
                        self.after(0, lambda: self._status.set_model("offline", False))
                except Exception:
                    pass
                time.sleep(10)

        threading.Thread(target=check, daemon=True).start()

    # ─────────────────────────────────────────────────────────
    # Misc helpers
    # ─────────────────────────────────────────────────────────

    def _show_welcome(self) -> None:
        agent_name = self._cfg.get("agent.name", "Aria")
        model      = self._cfg.get("llm.model", "qwen2.5:14b")
        self._chat.add_message(
            f"Hi, I'm **{agent_name}** — your local AI agent.\n\n"
            f"Running on **{model}** (fully offline).\n\n"
            "I can read and write files, run terminal commands, search the web, "
            "and answer questions from your personal knowledge base.\n\n"
            "Drop a file here to add it to my memory, or just start typing.",
            TYPE_AGENT,
        )

    def _update_char_count(self, event) -> None:
        n = len(self._input_box.get("1.0", "end").strip())
        self._char_count.configure(text=f"{n}" if n > 0 else "")

    def _update_ws_char_count(self, event) -> None:
        n = len(self._ws_input_box.get("1.0", "end").strip())
        self._ws_char_count.configure(text=f"{n}" if n > 0 else "")

    def _on_theme_change(self, key, old, new) -> None:
        self._theme = _get_theme(new)
        ctk.set_appearance_mode(new)

    def run(self) -> None:
        """Start the main event loop."""
        self.mainloop()
