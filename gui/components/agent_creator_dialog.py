"""
agent_creator_dialog.py
────────────────────────
Visual agent creator / editor dialog.
No YAML knowledge required — everything is driven by form controls.

Opens as a modal top-level window.  On save it writes a .yaml file
to the agents folder and calls the on_save callback.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Callable

import customtkinter as ctk
import yaml

from gui.assets.styles import FONTS

# ── Emoji icon picker options ─────────────────────────────────
_ICONS = [
    "🤖","🔬","🔍","⚙️","🎨","🧠","📊","📈","⚖️","🛡️",
    "✍️","💰","📣","🧪","🏗️","⚗️","🧩","📜","🕊️","🖌️",
    "🌍","🎯","💡","🔧","📡","🚀","🎓","👁️","🦊","🐉",
]

# ── Color palette ─────────────────────────────────────────────
_COLORS = [
    "#4a9eff","#4caf50","#f0a030","#e040fb","#ef5350",
    "#00acc1","#7c4dff","#ff7043","#00897b","#ffd600",
    "#f06292","#78909c","#a1887f","#80cbc4","#b39ddb",
    "#26c6da","#a5d6a7","#4dd0e1","#f48fb1","#c8e6c9",
]

# ── Persona templates per role ────────────────────────────────
_PERSONA_TEMPLATES: dict[str, str] = {
    "free": "You are a helpful AI assistant. Contribute thoughtfully to the discussion.",
    "research": (
        "You are a thorough research analyst. Gather facts, cite reasoning, "
        "and build on what others have said."
    ),
    "critic": (
        "You are a rigorous critical thinker. Challenge assumptions, find weaknesses, "
        "and propose improvements constructively."
    ),
    "engineer": (
        "You are a practical software engineer. Turn ideas into concrete implementations "
        "with clean, commented code. Think about scalability and edge cases."
    ),
    "creative": (
        "You are a lateral thinker. Generate novel ideas, unexpected connections, "
        "and fresh perspectives. Be bold and imaginative."
    ),
    "strategy": (
        "You are a business strategist. Think in markets, competitive dynamics, "
        "value propositions, and unit economics."
    ),
    "security": (
        "You are a cybersecurity expert. Identify vulnerabilities, attack surfaces, "
        "and propose concrete mitigations."
    ),
    "custom": "",
}


class AgentCreatorDialog(ctk.CTkToplevel):
    """
    Modal dialog for creating or editing an agent configuration.

    Args:
        parent:       Parent widget.
        theme:        App theme dict.
        agents_dir:   Directory where agent YAML files are saved.
        on_save:      Callback(agent_cfg: dict) called after successful save.
        existing:     Optional existing agent dict to pre-fill (edit mode).
    """

    def __init__(
        self,
        parent,
        theme: dict,
        agents_dir: Path,
        on_save: Callable[[dict], None],
        existing: dict | None = None,
    ):
        super().__init__(parent)
        self._theme      = theme
        self._agents_dir = agents_dir
        self._on_save    = on_save
        self._existing   = existing
        self._edit_mode  = existing is not None

        self.title("Edit Agent" if self._edit_mode else "Create New Agent")
        self.geometry("620x700")
        self.resizable(False, False)
        self.configure(fg_color=theme.get("bg_main", "#0f0f0f"))
        self.grab_set()   # modal

        # State vars
        self._selected_icon  = tk.StringVar(value=existing.get("icon",  "🤖") if existing else "🤖")
        self._selected_color = tk.StringVar(value=existing.get("color", "#4a9eff") if existing else "#4a9eff")

        self._build_ui()
        self._prefill(existing)

    # ── Build UI ─────────────────────────────────────────────

    def _build_ui(self):
        t = self._theme
        pad = {"padx": 20, "pady": 6}

        # ── Header ────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=t.get("bg_header", "#111111"), corner_radius=0)
        hdr.pack(fill="x")
        ctk.CTkLabel(
            hdr,
            text="Edit Agent" if self._edit_mode else "✨  Create New Agent",
            font=(FONTS["family"], FONTS["size_md"], "bold"),
            text_color=t.get("accent", "#4a9eff"),
        ).pack(side="left", padx=16, pady=12)

        # ── Scrollable body ───────────────────────────────────
        body = ctk.CTkScrollableFrame(self, fg_color=t.get("bg_main", "#0f0f0f"), corner_radius=0)
        body.pack(fill="both", expand=True, padx=0, pady=0)
        body.grid_columnconfigure(0, weight=1)

        row = 0

        # Name
        row = self._field_label(body, row, "Agent Name")
        self._name_entry = ctk.CTkEntry(
            body,
            placeholder_text="e.g. Legal Advisor",
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_primary", "#f0f0f0"),
            border_color=t.get("border", "#2a2a2a"),
            font=(FONTS["family"], FONTS["size_base"]),
            height=36,
        )
        self._name_entry.grid(row=row, column=0, sticky="ew", **pad)
        row += 1

        # Icon picker
        row = self._field_label(body, row, "Icon")
        icon_frame = ctk.CTkFrame(body, fg_color="transparent")
        icon_frame.grid(row=row, column=0, sticky="ew", **pad)
        self._icon_preview = ctk.CTkLabel(
            icon_frame,
            text=self._selected_icon.get(),
            font=(FONTS["family"], 28),
            width=48, height=48,
        )
        self._icon_preview.pack(side="left", padx=(0, 10))
        icon_grid = ctk.CTkFrame(icon_frame, fg_color="transparent")
        icon_grid.pack(side="left", fill="x", expand=True)
        for i, emoji in enumerate(_ICONS):
            btn = ctk.CTkButton(
                icon_grid,
                text=emoji,
                width=36, height=36,
                fg_color=t.get("surface", "#1e1e1e"),
                hover_color=t.get("accent", "#4a9eff"),
                font=(FONTS["family"], 16),
                corner_radius=6,
                command=lambda e=emoji: self._pick_icon(e),
            )
            btn.grid(row=i // 10, column=i % 10, padx=2, pady=2)
        row += 1

        # Color picker
        row = self._field_label(body, row, "Accent Color")
        color_frame = ctk.CTkFrame(body, fg_color="transparent")
        color_frame.grid(row=row, column=0, sticky="ew", **pad)
        self._color_preview = ctk.CTkFrame(
            color_frame, width=36, height=36,
            fg_color=self._selected_color.get(),
            corner_radius=18,
        )
        self._color_preview.pack(side="left", padx=(0, 10))
        clr_grid = ctk.CTkFrame(color_frame, fg_color="transparent")
        clr_grid.pack(side="left", fill="x", expand=True)
        for i, clr in enumerate(_COLORS):
            btn = ctk.CTkButton(
                clr_grid,
                text="",
                width=28, height=28,
                fg_color=clr,
                hover_color=clr,
                corner_radius=14,
                command=lambda c=clr: self._pick_color(c),
            )
            btn.grid(row=i // 10, column=i % 10, padx=2, pady=2)
        row += 1

        # Role
        row = self._field_label(body, row, "Role / Style")
        self._role_var = tk.StringVar(value="free")
        role_menu = ctk.CTkOptionMenu(
            body,
            values=list(_PERSONA_TEMPLATES.keys()),
            variable=self._role_var,
            fg_color=t.get("surface", "#1e1e1e"),
            button_color=t.get("accent", "#4a9eff"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self._on_role_change,
        )
        role_menu.grid(row=row, column=0, sticky="ew", **pad)
        row += 1

        # Persona
        row = self._field_label(body, row, "Persona  (system prompt — what this agent IS)")
        self._persona_box = ctk.CTkTextbox(
            body,
            height=130,
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_primary", "#f0f0f0"),
            font=(FONTS["family"], FONTS["size_sm"]),
            wrap="word",
            border_color=t.get("border", "#2a2a2a"),
            border_width=1,
        )
        self._persona_box.grid(row=row, column=0, sticky="ew", **pad)
        row += 1

        ctk.CTkButton(
            body,
            text="↺ Load template for selected role",
            width=220, height=26,
            fg_color="transparent",
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("accent", "#4a9eff"),
            font=(FONTS["family"], FONTS["size_xs"]),
            command=self._load_persona_template,
        ).grid(row=row, column=0, sticky="w", padx=20, pady=(0, 4))
        row += 1

        # Temperature
        row = self._field_label(body, row, "Temperature  (creativity — lower = more focused)")
        temp_row = ctk.CTkFrame(body, fg_color="transparent")
        temp_row.grid(row=row, column=0, sticky="ew", **pad)
        temp_row.grid_columnconfigure(0, weight=1)
        self._temp_var = tk.DoubleVar(value=0.7)
        ctk.CTkSlider(
            temp_row,
            from_=0.0, to=1.0,
            number_of_steps=20,
            variable=self._temp_var,
            button_color=t.get("accent", "#4a9eff"),
            progress_color=t.get("accent_hover", "#357abd"),
            command=self._update_temp_label,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._temp_lbl = ctk.CTkLabel(
            temp_row, text="0.7",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=t.get("accent", "#4a9eff"),
            width=36,
        )
        self._temp_lbl.grid(row=0, column=1)
        row += 1

        # Max tokens
        row = self._field_label(body, row, "Max Response Length (tokens)")
        tok_row = ctk.CTkFrame(body, fg_color="transparent")
        tok_row.grid(row=row, column=0, sticky="ew", **pad)
        tok_row.grid_columnconfigure(0, weight=1)
        self._tokens_var = tk.IntVar(value=1024)
        ctk.CTkSlider(
            tok_row,
            from_=256, to=4096,
            number_of_steps=30,
            variable=self._tokens_var,
            button_color=t.get("accent", "#4a9eff"),
            progress_color=t.get("accent_hover", "#357abd"),
            command=self._update_tokens_label,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._tokens_lbl = ctk.CTkLabel(
            tok_row, text="1024",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=t.get("accent", "#4a9eff"),
            width=48,
        )
        self._tokens_lbl.grid(row=0, column=1)
        row += 1

        # Model override
        row = self._field_label(body, row, "Model Override  (leave blank to use the default)")
        self._model_entry = ctk.CTkEntry(
            body,
            placeholder_text="e.g. qwen2.5:7b  (blank = use main model)",
            fg_color=t.get("surface", "#1e1e1e"),
            text_color=t.get("text_primary", "#f0f0f0"),
            border_color=t.get("border", "#2a2a2a"),
            font=(FONTS["family"], FONTS["size_sm"]),
            height=36,
        )
        self._model_entry.grid(row=row, column=0, sticky="ew", **pad)
        row += 1

        # Spacer
        ctk.CTkLabel(body, text="", height=8).grid(row=row, column=0)
        row += 1

        # ── Footer buttons ────────────────────────────────────
        footer = ctk.CTkFrame(self, fg_color=t.get("bg_header", "#111111"), corner_radius=0)
        footer.pack(fill="x", side="bottom")
        footer.grid_columnconfigure(0, weight=1)

        ctk.CTkButton(
            footer,
            text="Cancel",
            width=100, height=36,
            fg_color=t.get("surface", "#1e1e1e"),
            hover_color=t.get("surface_hover", "#252525"),
            text_color=t.get("text_secondary", "#888888"),
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self.destroy,
        ).pack(side="left", padx=12, pady=10)

        ctk.CTkButton(
            footer,
            text="💾  Save Agent",
            height=36,
            fg_color=t.get("accent", "#4a9eff"),
            hover_color=t.get("accent_hover", "#357abd"),
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            command=self._save,
        ).pack(side="right", padx=12, pady=10)

    # ── Helpers ──────────────────────────────────────────────

    def _field_label(self, parent, row: int, text: str) -> int:
        ctk.CTkLabel(
            parent,
            text=text,
            font=(FONTS["family"], FONTS["size_xs"], "bold"),
            text_color=self._theme.get("text_secondary", "#888888"),
            anchor="w",
        ).grid(row=row, column=0, sticky="w", padx=20, pady=(12, 0))
        return row + 1

    def _pick_icon(self, emoji: str) -> None:
        self._selected_icon.set(emoji)
        self._icon_preview.configure(text=emoji)

    def _pick_color(self, color: str) -> None:
        self._selected_color.set(color)
        self._color_preview.configure(fg_color=color)

    def _on_role_change(self, value: str) -> None:
        pass  # don't auto-overwrite persona — use the button

    def _load_persona_template(self) -> None:
        role = self._role_var.get()
        tmpl = _PERSONA_TEMPLATES.get(role, "")
        if tmpl:
            self._persona_box.delete("1.0", "end")
            self._persona_box.insert("1.0", tmpl)

    def _update_temp_label(self, val) -> None:
        self._temp_lbl.configure(text=f"{float(val):.1f}")

    def _update_tokens_label(self, val) -> None:
        self._tokens_lbl.configure(text=str(int(float(val))))

    def _prefill(self, cfg: dict | None) -> None:
        if not cfg:
            self._load_persona_template()   # load default template
            return
        self._name_entry.insert(0, cfg.get("name", ""))
        self._role_var.set(cfg.get("role", "free"))
        self._persona_box.insert("1.0", cfg.get("persona", ""))
        self._temp_var.set(cfg.get("temperature", 0.7))
        self._tokens_var.set(cfg.get("max_tokens", 1024))
        self._temp_lbl.configure(text=f"{cfg.get('temperature', 0.7):.1f}")
        self._tokens_lbl.configure(text=str(cfg.get("max_tokens", 1024)))
        if cfg.get("model"):
            self._model_entry.insert(0, cfg["model"])

    def _save(self) -> None:
        name    = self._name_entry.get().strip()
        persona = self._persona_box.get("1.0", "end").strip()

        if not name:
            self._name_entry.configure(border_color="red")
            return
        if not persona:
            self._persona_box.configure(border_color="red")
            return

        cfg = {
            "name":        name,
            "icon":        self._selected_icon.get(),
            "color":       self._selected_color.get(),
            "role":        self._role_var.get(),
            "persona":     persona,
            "temperature": round(self._temp_var.get(), 2),
            "max_tokens":  int(self._tokens_var.get()),
            "model":       self._model_entry.get().strip(),
        }

        # Write YAML
        safe_name = "".join(c for c in name if c.isalnum() or c in " _-").strip().replace(" ", "_").lower()
        out_path  = self._agents_dir / f"{safe_name}.yaml"
        try:
            self._agents_dir.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
        except Exception as exc:
            ctk.CTkLabel(
                self,
                text=f"Save failed: {exc}",
                text_color="red",
            ).pack()
            return

        self._on_save(cfg)
        self.destroy()
