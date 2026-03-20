"""
chat_view.py
────────────
The main chat display area with:
  • Scrollable message list
  • Rounded message bubbles with Segoe UI typography
  • User / Agent / Tool-call / Thought differentiation
  • Streaming token-by-token rendering
  • Drag-and-drop file attachment support
  • Copy-to-clipboard on bubble click
  • Syntax-highlighted code blocks (optional)
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Callable

import customtkinter as ctk

from gui.assets.styles import DARK, FONTS, LAYOUT


# ── Message types ──────────────────────────────────────────────
TYPE_USER   = "user"
TYPE_AGENT  = "agent"
TYPE_TOOL   = "tool"
TYPE_THINK  = "thought"
TYPE_ERROR  = "error"
TYPE_SYSTEM = "system"


class ChatView(ctk.CTkFrame):
    """
    Scrollable chat view that renders messages as styled bubbles.
    Supports token streaming and drag-and-drop file ingestion.
    """

    def __init__(
        self,
        parent,
        theme: dict,
        on_file_drop: Callable[[list[str]], None] | None = None,
        **kwargs,
    ):
        super().__init__(
            parent,
            fg_color=theme.get("bg_chat", "#161616"),
            corner_radius=0,
            **kwargs,
        )
        self._theme        = theme
        self._on_file_drop = on_file_drop
        self._stream_widget: ctk.CTkTextbox | None = None
        self._stream_buffer = ""

        self._build_ui()
        self._setup_drag_drop()

    def _build_ui(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ── Scrollable container ──────────────────────────────
        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=self._theme.get("bg_chat", "#161616"),
            scrollbar_button_color=self._theme.get("scrollbar", "#2a2a2a"),
            scrollbar_button_hover_color=self._theme.get("scrollbar_hover", "#3a3a3a"),
            corner_radius=0,
        )
        self._scroll.grid(row=0, column=0, sticky="nsew")
        self._scroll.grid_columnconfigure(0, weight=1)

        # ── Drop zone overlay (shown during drag) ─────────────
        self._drop_overlay = ctk.CTkLabel(
            self,
            text="📂  Drop files to add to knowledge base",
            font=(FONTS["family"], FONTS["size_lg"]),
            fg_color=self._theme.get("overlay_dark", "#0a0a0a"),
            corner_radius=12,
        )
        # Not visible by default; shown on drag-enter

        self._row = 0   # Track next row in scroll frame

    def _setup_drag_drop(self) -> None:
        """Enable TkinterDnD2 drag-and-drop if available."""
        try:
            self._scroll.drop_target_register("DND_Files")
            self._scroll.dnd_bind("<<Drop>>",       self._handle_drop)
            self._scroll.dnd_bind("<<DragEnter>>",  self._on_drag_enter)
            self._scroll.dnd_bind("<<DragLeave>>",  self._on_drag_leave)
        except (AttributeError, tk.TclError):
            pass  # tkinterdnd2 not available or not needed

    # ── Public API ─────────────────────────────────────────────

    def add_message(
        self,
        content: str,
        msg_type: str = TYPE_AGENT,
        timestamp: float | None = None,
    ) -> None:
        """Append a complete message bubble. Thread-safe."""
        self.after(0, self._render_message, content, msg_type, timestamp or time.time())

    def start_stream(self, msg_type: str = TYPE_AGENT) -> None:
        """Begin a streaming response bubble."""
        self.after(0, self._create_stream_bubble, msg_type)

    def append_stream_token(self, token: str) -> None:
        """Append a streaming token to the current stream bubble."""
        self.after(0, self._append_token, token)

    def end_stream(self) -> None:
        """Finalize the streaming bubble."""
        self.after(0, self._finalize_stream)

    def clear(self) -> None:
        """Remove all messages."""
        self.after(0, self._clear_all)

    # ── Internal rendering ─────────────────────────────────────

    def _render_message(
        self, content: str, msg_type: str, timestamp: float
    ) -> None:
        bubble_frame = self._make_bubble_frame(msg_type)
        self._fill_text_widget(bubble_frame, content, msg_type)
        self._add_timestamp(bubble_frame, timestamp)
        self._scroll_to_bottom()

    def _create_stream_bubble(self, msg_type: str) -> None:
        bubble_frame = self._make_bubble_frame(msg_type)
        self._stream_widget = self._fill_text_widget(bubble_frame, "▋", msg_type)
        self._stream_buffer = ""
        self._scroll_to_bottom()

    def _append_token(self, token: str) -> None:
        if self._stream_widget is None:
            return
        self._stream_buffer += token
        self._stream_widget.configure(state="normal")
        self._stream_widget.delete("1.0", "end")
        self._stream_widget.insert("1.0", self._stream_buffer + "▋")
        self._stream_widget.configure(state="disabled")
        self._scroll_to_bottom()

    def _finalize_stream(self) -> None:
        if self._stream_widget is None:
            return
        self._stream_widget.configure(state="normal")
        self._stream_widget.delete("1.0", "end")
        self._stream_widget.insert("1.0", self._stream_buffer)
        self._stream_widget.configure(state="disabled")
        self._stream_widget = None

    def _make_bubble_frame(self, msg_type: str) -> ctk.CTkFrame:
        theme   = self._theme
        is_user = msg_type == TYPE_USER

        bg_map = {
            TYPE_USER:   theme.get("bubble_user",  "#1c3a5e"),
            TYPE_AGENT:  theme.get("bubble_agent", "#1a1a1a"),
            TYPE_TOOL:   theme.get("bubble_tool",  "#1a2d1a"),
            TYPE_THINK:  theme.get("bubble_think", "#2a1f0a"),
            TYPE_ERROR:  theme.get("bubble_error", "#2d1a1a"),
            TYPE_SYSTEM: theme.get("surface",      "#1e1e1e"),
        }
        bg_color = bg_map.get(msg_type, theme.get("surface", "#1e1e1e"))

        outer = ctk.CTkFrame(
            self._scroll,
            fg_color="transparent",
        )
        outer.grid(
            row=self._row, column=0, sticky="ew",
            padx=LAYOUT["message_padding_x"],
            pady=(4, 0),
        )
        # Both columns expand so bubbles fill the available width properly
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_columnconfigure(1, weight=1)

        bubble = ctk.CTkFrame(
            outer,
            fg_color=bg_color,
            corner_radius=LAYOUT["bubble_corner_radius"],
        )
        # User: flush right with small left indent; Agent: flush left with small right indent
        padx = (80, 8) if is_user else (8, 80)
        bubble.grid(
            row=0,
            column=1 if is_user else 0,
            sticky="ew",
            padx=padx,
            pady=4,
        )
        bubble.grid_columnconfigure(0, weight=1)

        # Label for thought / tool / error
        if msg_type in (TYPE_THINK, TYPE_TOOL, TYPE_ERROR):
            label_map = {
                TYPE_THINK: ("🧠 Thinking", self._theme.get("text_think", "#f0c070")),
                TYPE_TOOL:  ("🔧 Tool Result", self._theme.get("text_tool", "#7ec89e")),
                TYPE_ERROR: ("⚠ Error", self._theme.get("text_error", "#f08080")),
            }
            lbl_text, lbl_color = label_map[msg_type]
            ctk.CTkLabel(
                bubble,
                text=lbl_text,
                font=(FONTS["family"], FONTS["size_xs"], "bold"),
                text_color=lbl_color,
                anchor="w",
            ).grid(row=0, column=0, padx=10, pady=(6, 0), sticky="w")

        self._row += 1
        return bubble

    def _fill_text_widget(
        self,
        parent: ctk.CTkFrame,
        content: str,
        msg_type: str,
    ) -> ctk.CTkTextbox:
        theme = self._theme
        color_map = {
            TYPE_USER:   theme.get("text_user",  "#e8f4fd"),
            TYPE_AGENT:  theme.get("text_agent", "#f0f0f0"),
            TYPE_TOOL:   theme.get("text_tool",  "#7ec89e"),
            TYPE_THINK:  theme.get("text_think", "#f0c070"),
            TYPE_ERROR:  theme.get("text_error", "#f08080"),
            TYPE_SYSTEM: theme.get("text_secondary", "#888888"),
        }
        bg_map = {
            TYPE_USER:   theme.get("bubble_user",  "#1c3a5e"),
            TYPE_AGENT:  theme.get("bubble_agent", "#1a1a1a"),
            TYPE_TOOL:   theme.get("bubble_tool",  "#1a2d1a"),
            TYPE_THINK:  theme.get("bubble_think", "#2a1f0a"),
            TYPE_ERROR:  theme.get("bubble_error", "#2d1a1a"),
            TYPE_SYSTEM: theme.get("surface",      "#1e1e1e"),
        }

        is_code = "```" in content
        font    = (FONTS["family_mono"], FONTS["size_sm"]) if is_code else (FONTS["family"], FONTS["size_base"])

        # Estimate visual lines accounting for word-wrap.
        # The bubble is ~75% of the window width minus padding — conservatively
        # assume ~80 chars per line for normal text, ~60 for mono/code.
        chars_per_line = 60 if is_code else 80
        total_lines = 0
        for raw_line in content.split("\n"):
            total_lines += max(1, (len(raw_line) + chars_per_line - 1) // chars_per_line)
        total_lines = max(total_lines, 1)

        # Height: each visual line ≈ 22px + padding; scrollbars appear past 30 lines
        MAX_VISIBLE = 40
        widget_height = min(total_lines, MAX_VISIBLE) * 22 + 16

        tb = ctk.CTkTextbox(
            parent,
            fg_color=bg_map.get(msg_type, theme.get("surface", "#1e1e1e")),
            text_color=color_map.get(msg_type, theme.get("text_primary", "#f0f0f0")),
            font=font,
            wrap="word",
            corner_radius=0,
            border_width=0,
            height=widget_height,
            activate_scrollbars=total_lines > MAX_VISIBLE,
        )
        tb.insert("1.0", content)
        tb.configure(state="disabled")
        tb.grid(row=1, column=0, padx=10, pady=(4, 8), sticky="ew")
        parent.grid_columnconfigure(0, weight=1)

        # Click to copy
        tb.bind("<Button-1>", lambda e: self._copy_text(content))
        tb.bind("<Enter>", lambda e: tb.configure(cursor="hand2"))
        tb.bind("<Leave>", lambda e: tb.configure(cursor=""))

        return tb

    def _add_timestamp(self, parent: ctk.CTkFrame, ts: float) -> None:
        from datetime import datetime
        time_str = datetime.fromtimestamp(ts).strftime("%H:%M")
        ctk.CTkLabel(
            parent,
            text=time_str,
            font=(FONTS["family"], FONTS["size_xs"]),
            text_color=self._theme.get("text_timestamp", "#444444"),
            anchor="e",
        ).grid(row=2, column=0, padx=10, pady=(0, 4), sticky="e")

    def _scroll_to_bottom(self) -> None:
        def _do_scroll():
            try:
                self._scroll._parent_canvas.yview_moveto(1.0)
            except Exception:
                pass
        self.after(10, _do_scroll)

    def _clear_all(self) -> None:
        for widget in self._scroll.winfo_children():
            widget.destroy()
        self._row = 0

    def _copy_text(self, text: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)

    # ── Drag & Drop ────────────────────────────────────────────

    def _handle_drop(self, event) -> None:
        self._drop_overlay.place_forget()
        raw = event.data
        # TkinterDnD2 wraps paths with spaces in {}
        import re
        paths = re.findall(r'\{([^}]+)\}|(\S+)', raw)
        files = [p[0] or p[1] for p in paths if p[0] or p[1]]
        if files and self._on_file_drop:
            self._on_file_drop(files)

    def _on_drag_enter(self, event) -> None:
        self._drop_overlay.place(relx=0.05, rely=0.3, relwidth=0.9, relheight=0.4)

    def _on_drag_leave(self, event) -> None:
        self._drop_overlay.place_forget()
