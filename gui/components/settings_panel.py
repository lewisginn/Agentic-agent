"""
settings_panel.py
─────────────────
Modal settings panel with tabs:
  • Model    — LLM provider, base URL, active model, generation params
  • Agent    — persona, tools, safety settings
  • RAG      — embedding model, chunk size, database path
  • Appearance — theme, font size
  • About    — version, GitHub update check
"""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from config import get_config
from gui.assets.styles import FONTS


class SettingsPanel(ctk.CTkToplevel):
    """
    A Toplevel modal dialog for application settings.
    All changes are written back to config.yaml in real-time.
    """

    def __init__(self, parent, theme: dict, on_restart_needed: Callable | None = None):
        super().__init__(parent)
        self._theme   = theme
        self._cfg     = get_config()
        self._on_restart = on_restart_needed

        self.title("Settings")
        self.geometry("720x560")
        self.resizable(False, False)
        self.configure(fg_color=theme.get("bg_app", "#0d0d0d"))
        self.grab_set()   # Modal behaviour
        self.focus_set()

        self._build_ui()
        self._load_values()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ── Tab view ──────────────────────────────────────────
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            segmented_button_fg_color=self._theme.get("surface", "#1e1e1e"),
            segmented_button_selected_color=self._theme.get("accent", "#4a9eff"),
            segmented_button_unselected_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
        )
        self._tabs.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        for tab_name in ("Model", "Agent", "RAG", "Appearance", "About"):
            self._tabs.add(tab_name)

        self._build_model_tab()
        self._build_agent_tab()
        self._build_rag_tab()
        self._build_appearance_tab()
        self._build_about_tab()

        # ── Save / Close ──────────────────────────────────────
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

        ctk.CTkButton(
            btn_row,
            text="Close",
            width=100, height=34,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            command=self.destroy,
        ).pack(side="right", padx=(4, 0))

        ctk.CTkButton(
            btn_row,
            text="Save",
            width=100, height=34,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#69b3ff"),
            command=self._save_all,
        ).pack(side="right")

    # ── Tab: Model ────────────────────────────────────────────

    def _build_model_tab(self) -> None:
        tab = self._tabs.tab("Model")
        tab.grid_columnconfigure(1, weight=1)
        fields = [
            ("Provider",     "llm.provider",    "entry",  "ollama"),
            ("API Base URL", "llm.base_url",    "entry",  "http://localhost:11434"),
            ("Active Model", "llm.model",       "entry",  "llama3:8b"),
            ("Temperature",  "llm.temperature", "slider", (0.0, 1.5, 0.1)),
            ("Max Tokens",   "llm.max_tokens",  "entry",  "4096"),
            ("Context Len",  "llm.context_window", "entry", "8192"),
        ]
        self._model_widgets = {}
        for row, (label, key, kind, default) in enumerate(fields):
            ctk.CTkLabel(
                tab, text=label,
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_secondary", "#888888"),
                anchor="w",
            ).grid(row=row, column=0, sticky="w", padx=(12, 8), pady=6)

            if kind == "entry":
                w = ctk.CTkEntry(
                    tab,
                    fg_color=self._theme.get("bg_input", "#1a1a1a"),
                    border_color=self._theme.get("border", "#2a2a2a"),
                    text_color=self._theme.get("text_primary", "#f0f0f0"),
                    font=(FONTS["family"], FONTS["size_sm"]),
                )
                w.grid(row=row, column=1, sticky="ew", padx=(0, 12), pady=6)
            elif kind == "slider":
                mn, mx, step = default
                w = ctk.CTkSlider(
                    tab,
                    from_=mn, to=mx,
                    fg_color=self._theme.get("surface", "#1e1e1e"),
                    progress_color=self._theme.get("accent", "#4a9eff"),
                    button_color=self._theme.get("accent", "#4a9eff"),
                )
                w.grid(row=row, column=1, sticky="ew", padx=(0, 12), pady=6)

            self._model_widgets[key] = w

        # Refresh models button
        ctk.CTkButton(
            tab,
            text="↺ Refresh Model List",
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#252525"),
            text_color=self._theme.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self._refresh_models,
        ).grid(row=len(fields), column=0, columnspan=2, padx=12, pady=8, sticky="w")

        self._model_list_label = ctk.CTkLabel(
            tab, text="",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_muted", "#555555"),
            anchor="w",
            wraplength=400,
        )
        self._model_list_label.grid(
            row=len(fields) + 1, column=0, columnspan=2, padx=12, sticky="w"
        )

    # ── Tab: Agent ────────────────────────────────────────────

    def _build_agent_tab(self) -> None:
        tab = self._tabs.tab("Agent")
        tab.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            tab, text="Agent Name",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#888888"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=6)
        self._agent_name = ctk.CTkEntry(
            tab,
            fg_color=self._theme.get("bg_input", "#1a1a1a"),
            border_color=self._theme.get("border", "#2a2a2a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
        )
        self._agent_name.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=6)

        ctk.CTkLabel(
            tab, text="Persona",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#888888"),
        ).grid(row=1, column=0, sticky="nw", padx=12, pady=6)
        self._persona_box = ctk.CTkTextbox(
            tab, height=120,
            fg_color=self._theme.get("bg_input", "#1a1a1a"),
            border_color=self._theme.get("border", "#2a2a2a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
        )
        self._persona_box.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=6)

        # Tool toggles
        ctk.CTkLabel(
            tab, text="Tools",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#888888"),
        ).grid(row=2, column=0, sticky="nw", padx=12, pady=6)

        self._tool_switches = {}
        tool_frame = ctk.CTkFrame(tab, fg_color="transparent")
        tool_frame.grid(row=2, column=1, sticky="w", padx=(0, 12), pady=6)
        for i, (tname, tkey) in enumerate([
            ("File Read/Write", "agent.tools.file_read"),
            ("Terminal",        "agent.tools.terminal"),
            ("Web Search",      "agent.tools.web_search"),
            ("RAG Search",      "agent.tools.rag_search"),
        ]):
            sw = ctk.CTkSwitch(
                tool_frame,
                text=tname,
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_primary", "#f0f0f0"),
                progress_color=self._theme.get("accent", "#4a9eff"),
            )
            sw.grid(row=i // 2, column=i % 2, padx=(0, 16), pady=2, sticky="w")
            self._tool_switches[tkey] = sw

    # ── Tab: RAG ──────────────────────────────────────────────

    def _build_rag_tab(self) -> None:
        tab = self._tabs.tab("RAG")
        tab.grid_columnconfigure(1, weight=1)
        fields = [
            ("Embedding Model", "rag.embedding_model", "BAAI/bge-small-en-v1.5"),
            ("Device",          "rag.embedding_device", "cpu"),
            ("DB Path",         "rag.db_path", "./data/chroma_db"),
            ("Chunk Size",      "rag.chunk_size", "512"),
            ("Chunk Overlap",   "rag.chunk_overlap", "64"),
            ("Top K",           "rag.top_k", "5"),
        ]
        self._rag_widgets = {}
        for row, (label, key, default) in enumerate(fields):
            ctk.CTkLabel(
                tab, text=label,
                font=(FONTS["family"], FONTS["size_sm"]),
                text_color=self._theme.get("text_secondary", "#888888"),
            ).grid(row=row, column=0, sticky="w", padx=12, pady=6)
            w = ctk.CTkEntry(
                tab,
                fg_color=self._theme.get("bg_input", "#1a1a1a"),
                border_color=self._theme.get("border", "#2a2a2a"),
                text_color=self._theme.get("text_primary", "#f0f0f0"),
            )
            w.grid(row=row, column=1, sticky="ew", padx=(0, 12), pady=6)
            self._rag_widgets[key] = w

    # ── Tab: Appearance ───────────────────────────────────────

    def _build_appearance_tab(self) -> None:
        tab = self._tabs.tab("Appearance")
        tab.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            tab, text="Theme",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#888888"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=6)
        self._theme_menu = ctk.CTkOptionMenu(
            tab,
            values=["dark", "light", "system"],
            fg_color=self._theme.get("surface", "#1e1e1e"),
            button_color=self._theme.get("accent", "#4a9eff"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
        )
        self._theme_menu.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=6)

    # ── Tab: About ────────────────────────────────────────────

    def _build_about_tab(self) -> None:
        tab = self._tabs.tab("About")
        ctk.CTkLabel(
            tab,
            text="LocalAgent v1.0.0",
            font=(FONTS["family"], FONTS["size_xl"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
        ).pack(pady=(20, 4))
        ctk.CTkLabel(
            tab,
            text="100% local, offline-capable AI agent.\nRunning on Ollama + ChromaDB + sentence-transformers.",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#888888"),
            justify="center",
        ).pack(pady=(0, 16))
        ctk.CTkButton(
            tab,
            text="Check for Updates on GitHub",
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#69b3ff"),
            command=self._check_updates,
        ).pack()

    # ── Load / Save ───────────────────────────────────────────

    def _load_values(self) -> None:
        # Model tab
        for key, widget in self._model_widgets.items():
            val = self._cfg.get(key, "")
            if isinstance(widget, ctk.CTkEntry):
                widget.delete(0, "end")
                widget.insert(0, str(val))
            elif isinstance(widget, ctk.CTkSlider):
                try:
                    widget.set(float(val))
                except Exception:
                    pass

        # Agent tab
        self._agent_name.delete(0, "end")
        self._agent_name.insert(0, self._cfg.get("agent.name", "Aria"))
        self._persona_box.delete("1.0", "end")
        self._persona_box.insert("1.0", self._cfg.get("agent.persona", ""))
        for key, sw in self._tool_switches.items():
            if self._cfg.get(key, True):
                sw.select()
            else:
                sw.deselect()

        # RAG tab
        for key, widget in self._rag_widgets.items():
            val = self._cfg.get(key, "")
            widget.delete(0, "end")
            widget.insert(0, str(val))

        # Appearance tab
        self._theme_menu.set(self._cfg.get("app.theme", "dark"))

    def _save_all(self) -> None:
        # Model
        for key, widget in self._model_widgets.items():
            if isinstance(widget, ctk.CTkEntry):
                self._cfg.set(key, widget.get())
            elif isinstance(widget, ctk.CTkSlider):
                self._cfg.set(key, round(widget.get(), 3))

        # Agent
        self._cfg.set("agent.name", self._agent_name.get())
        self._cfg.set("agent.persona", self._persona_box.get("1.0", "end").strip())
        for key, sw in self._tool_switches.items():
            self._cfg.set(key, sw.get() == 1)

        # RAG
        for key, widget in self._rag_widgets.items():
            self._cfg.set(key, widget.get())

        # Appearance
        theme = self._theme_menu.get()
        self._cfg.set("app.theme", theme)
        ctk.set_appearance_mode(theme)

        if self._on_restart:
            self._on_restart()

    def _refresh_models(self) -> None:
        from core.llm_client import LLMClient
        try:
            client = LLMClient()
            models = client.list_models()
            if models:
                self._model_list_label.configure(
                    text="Available: " + ", ".join(models)
                )
            else:
                self._model_list_label.configure(text="No models found — is Ollama running?")
        except Exception as exc:
            self._model_list_label.configure(text=f"Error: {exc}")

    def _check_updates(self) -> None:
        import webbrowser
        webbrowser.open(self._cfg.get("app.github_repo", ""))
