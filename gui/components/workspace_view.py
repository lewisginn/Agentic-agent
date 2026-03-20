"""
workspace_view.py
─────────────────
Folder Workspace tab — modelled on Claude Desktop's Projects.

Layout:
  ┌─────────────────┬────────────────────────────────────────┐
  │ 📁 Folder tree  │  Chat / agent response area            │
  │                 │                                        │
  │  ▶ project/     │  [Agent reads selected files &         │
  │    README.md ✓  │   answers questions about them]        │
  │    main.py   ✓  │                                        │
  │    data/        │                                        │
  │      ▶ raw/     │  ──────────────────────────────────    │
  │                 │  Input bar + ⚡ Auto toggle             │
  └─────────────────┴────────────────────────────────────────┘

Selected files are injected as context into every agent message.
The agent can also read/write files via its tools.
"""

from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Callable

import customtkinter as ctk

from config import get_config
from core.agent_arena import PROJECT_ROOT
from gui.assets.styles import FONTS

# Max characters of file content injected per selected file
_MAX_FILE_INJECT = 8_000
_TEXT_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".json",
    ".yaml", ".yml", ".toml", ".md", ".txt", ".csv", ".xml", ".sh",
    ".bat", ".ps1", ".sql", ".env", ".gitignore", ".dockerfile",
    ".java", ".cpp", ".c", ".h", ".rs", ".go", ".rb", ".php",
}


class WorkspaceView(ctk.CTkFrame):
    """
    Folder workspace panel.
    Exposes `start_agent_cb` — set by main_window to route messages.
    """

    def __init__(
        self,
        parent,
        theme: dict,
        on_send: Callable[[str, list[dict]], None],   # (message, file_contexts)
        **kwargs,
    ):
        super().__init__(
            parent,
            fg_color=theme.get("bg_main", "#0f0f0f"),
            corner_radius=0,
            **kwargs,
        )
        self._theme    = theme
        self._on_send  = on_send
        self._cfg      = get_config()
        self._root_dir: Path | None = None
        self._selected_files: set[Path] = set()
        self._tree_items: dict[str, tk.BooleanVar] = {}  # path → checked

        self._build_ui()
        # Do NOT auto-scan at startup — scanning on init blocks the main thread.
        # The user picks a folder via "📂 Open Folder", which then scans.

    # ── Build UI ─────────────────────────────────────────────

    def _build_ui(self):
        t = self._theme
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # ── Left: file tree panel ─────────────────────────────
        self._left = ctk.CTkFrame(
            self, fg_color=t.get("bg_sidebar", "#141414"),
            corner_radius=0, width=240,
        )
        self._left.grid(row=0, column=0, sticky="nsew")
        self._left.grid_propagate(False)
        self._left.grid_rowconfigure(1, weight=1)
        self._left.grid_columnconfigure(0, weight=1)

        # Folder header + browse button
        hdr = ctk.CTkFrame(self._left, fg_color=t.get("bg_header", "#111111"), corner_radius=0)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.grid_columnconfigure(0, weight=1)

        self._folder_lbl = ctk.CTkLabel(
            hdr,
            text="📁  No folder open",
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            text_color=t.get("text_secondary", "#888888"),
            anchor="w",
        )
        self._folder_lbl.grid(row=0, column=0, padx=10, pady=6, sticky="w")

        btn_row = ctk.CTkFrame(hdr, fg_color="transparent")
        btn_row.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))

        ctk.CTkButton(
            btn_row, text="📂 Open Folder", height=28,
            fg_color=t.get("accent", "#4a9eff"),
            hover_color=t.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            command=self._browse_folder,
        ).pack(side="left", fill="x", expand=True, padx=(0, 3))

        ctk.CTkButton(
            btn_row, text="🔄", width=28, height=28,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=lambda: self._load_folder(self._root_dir) if self._root_dir else None,
        ).pack(side="left")

        # File tree (scrollable)
        self._tree_scroll = ctk.CTkScrollableFrame(
            self._left, fg_color="transparent", corner_radius=0
        )
        self._tree_scroll.grid(row=1, column=0, sticky="nsew", padx=2)
        self._tree_scroll.grid_columnconfigure(0, weight=1)
        self._tree_row = 0

        # Selected-files count badge
        self._sel_lbl = ctk.CTkLabel(
            self._left,
            text="No files selected",
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=t.get("text_muted", "#555555"),
            anchor="w",
        )
        self._sel_lbl.grid(row=2, column=0, padx=10, pady=6, sticky="w")

        ctk.CTkButton(
            self._left,
            text="✓ Select All  /  ✗ None",
            height=26,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._toggle_all_selection,
        ).grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 8))

        # ── Right: chat area ──────────────────────────────────
        self._right = ctk.CTkFrame(
            self, fg_color=t.get("bg_main", "#0f0f0f"), corner_radius=0
        )
        self._right.grid(row=0, column=1, sticky="nsew")
        self._right.grid_rowconfigure(0, weight=1)
        self._right.grid_columnconfigure(0, weight=1)

    # ── Public API (wired by main_window) ─────────────────────

    def attach_chat(self, chat_widget, input_area) -> None:
        """
        Attach existing chat + input widgets into the right panel.
        Called once from main_window after both are created.
        Both widgets must already be parented to self._right.
        NOTE: Do NOT use grid(in_=...) — CTk's internal widget wrapping makes
        the in_= parameter unreliable. Call grid() directly on the widgets.
        """
        # row 0 = chat feed (expands), row 1 = input bar (fixed height)
        self._right.grid_rowconfigure(0, weight=1)
        self._right.grid_rowconfigure(1, weight=0)
        self._right.grid_columnconfigure(0, weight=1)
        chat_widget.grid(row=0, column=0, sticky="nsew")
        input_area.grid(row=1, column=0, sticky="ew")

    def get_selected_contexts(self) -> list[dict]:
        """Return file contents for all checked files, for injection into agent context."""
        contexts = []
        for path, var in self._tree_items.items():
            if not var.get():
                continue
            p = Path(path)
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
                if len(text) > _MAX_FILE_INJECT:
                    text = text[:_MAX_FILE_INJECT] + f"\n… [truncated — {len(text)} chars total]"
                contexts.append({"path": str(p), "name": p.name, "content": text})
            except Exception:
                pass
        return contexts

    def get_folder_summary(self) -> str:
        """Short description of the open folder for the agent's system prompt."""
        if not self._root_dir:
            return ""
        # Use only the files we already indexed in the tree (no extra rglob)
        names = [Path(p).name for p in self._tree_items][:40]
        return (
            f"You are working in the folder: {self._root_dir}\n"
            f"Files in tree: {', '.join(names)}"
            + ("…" if len(self._tree_items) > 40 else "")
        )

    # ── Folder loading ────────────────────────────────────────

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory(
            title="Open workspace folder",
            initialdir=str(self._root_dir or PROJECT_ROOT),
        )
        if folder:
            self._load_folder(Path(folder))

    def _load_folder(self, path: Path) -> None:
        self._root_dir = path
        short = path.name if path else "—"
        self._folder_lbl.configure(text=f"📁  {short}")
        self._tree_items.clear()
        self._selected_files.clear()
        for w in self._tree_scroll.winfo_children():
            w.destroy()
        self._tree_row = 0
        self._widget_count = 0   # reset per-load widget counter
        if path and path.is_dir():
            self._render_dir(path, depth=0)
        self._update_sel_label()

    def _render_dir(self, dir_path: Path, depth: int) -> None:
        MAX_DEPTH   = 3   # limit recursion depth
        MAX_WIDGETS = 200  # never create more than 200 rows — keeps UI snappy
        if depth > MAX_DEPTH:
            return
        try:
            items = sorted(dir_path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except PermissionError:
            return

        for item in items:
            if getattr(self, "_widget_count", 0) >= MAX_WIDGETS:
                ctk.CTkLabel(
                    self._tree_scroll,
                    text=f"  … (too many files — open a subfolder)",
                    font=(FONTS["family"], FONTS["size_xs"]),
                    text_color=self._theme.get("text_muted", "#555555"),
                    anchor="w",
                ).grid(row=self._tree_row, column=0, sticky="ew", padx=8)
                self._tree_row += 1
                return
            if item.name.startswith(".") and depth > 0:
                continue   # hide dotfiles inside subdirs
            if item.name in ("__pycache__", "node_modules", ".git", ".venv", "venv"):
                continue
            if item.is_dir():
                self._add_dir_row(item, depth)
                self._render_dir(item, depth + 1)
            elif item.suffix.lower() in _TEXT_EXTS or item.stat().st_size < 500_000:
                self._add_file_row(item, depth)

    def _add_dir_row(self, path: Path, depth: int) -> None:
        self._widget_count = getattr(self, "_widget_count", 0) + 1
        t   = self._theme
        row = ctk.CTkFrame(self._tree_scroll, fg_color="transparent", height=22)
        row.grid(row=self._tree_row, column=0, sticky="ew", padx=(depth * 14, 0))
        self._tree_row += 1
        ctk.CTkLabel(
            row,
            text=f"▶  {path.name}/",
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            text_color=t.get("text_secondary", "#888888"),
            anchor="w",
        ).pack(side="left", padx=(4, 0))

    def _add_file_row(self, path: Path, depth: int) -> None:
        self._widget_count = getattr(self, "_widget_count", 0) + 1
        t   = self._theme
        var = tk.BooleanVar(value=False)
        self._tree_items[str(path)] = var

        row = ctk.CTkFrame(self._tree_scroll, fg_color="transparent")
        row.grid(row=self._tree_row, column=0, sticky="ew", padx=(depth * 14 + 2, 4), pady=1)
        row.grid_columnconfigure(1, weight=1)
        self._tree_row += 1

        ctk.CTkCheckBox(
            row, text="", variable=var,
            width=18, checkbox_width=14, checkbox_height=14,
            fg_color=t.get("accent", "#4a9eff"),
            hover_color=t.get("accent_hover", "#357abd"),
            command=self._update_sel_label,
        ).grid(row=0, column=0, padx=(0, 4))

        icon = _file_icon(path)
        btn = ctk.CTkButton(
            row,
            text=f"{icon} {path.name}",
            height=22,
            fg_color="transparent",
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_xs"]),
            anchor="w",
            command=lambda p=path, v=var: self._toggle_file(p, v),
        )
        btn.grid(row=0, column=1, sticky="ew")

    def _toggle_file(self, path: Path, var: tk.BooleanVar) -> None:
        var.set(not var.get())
        self._update_sel_label()

    def _toggle_all_selection(self) -> None:
        any_checked = any(v.get() for v in self._tree_items.values())
        for var in self._tree_items.values():
            var.set(not any_checked)
        self._update_sel_label()

    def _update_sel_label(self) -> None:
        n = sum(1 for v in self._tree_items.values() if v.get())
        if n == 0:
            self._sel_lbl.configure(text="No files selected")
        else:
            self._sel_lbl.configure(text=f"{n} file{'s' if n != 1 else ''} in context")


def _file_icon(path: Path) -> str:
    ext = path.suffix.lower()
    icons = {
        ".py": "🐍", ".js": "📜", ".ts": "📜", ".jsx": "⚛", ".tsx": "⚛",
        ".html": "🌐", ".css": "🎨", ".json": "📋", ".yaml": "⚙️", ".yml": "⚙️",
        ".md": "📝", ".txt": "📄", ".csv": "📊", ".pdf": "📕",
        ".sh": "💻", ".bat": "💻", ".ps1": "💻",
        ".jpg": "🖼", ".jpeg": "🖼", ".png": "🖼", ".gif": "🖼",
        ".zip": "📦", ".tar": "📦", ".sql": "🗄",
    }
    return icons.get(ext, "📄")
