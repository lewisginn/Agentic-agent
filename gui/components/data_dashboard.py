"""
data_dashboard.py
─────────────────
Training Data Composition Dashboard for LocalAgent.

Opens as a Toplevel window. Shows a real-time breakdown of every
training data source so you can see at a glance how much of the
fine-tune is built on real agent conversations vs. synthetic data.

Panels:
  ① Source Breakdown
    • Horizontal bar chart (CTk Canvas) coloured by data type:
        🟢 collected.jsonl  — real agent conversations (highest quality)
        🔵 train.jsonl      — curated LocalAgent-style examples
        🟡 alpaca.jsonl     — general instruction following
        🟠 code_alpaca.jsonl — code instructions
        🔴 val_train.jsonl  — validation split (not used in training)
    • Each bar shows example count and % of total.

  ② Freshness Indicator
    • Shows the last-modified time of collected.jsonl.
    • A "staleness" colour: green (<1 h), amber (1–24 h), red (>24 h).
    • Reinforces the habit of using the agent to generate real data.

  ③ Harvest Control
    • "🌾 Harvest Now" button runs collect_conversations.py inline and
      shows stdout/stderr in a small scrollable log box.
    • Auto-refreshes the chart after harvest completes.

  ④ Total counter
    • Big number: total training examples ready.
    • Recommended target callout (≥ 100K for a strong LoRA run).

Usage:
    from gui.components.data_dashboard import DataDashboard
    DataDashboard(parent, project_root=Path(__file__).parent.parent)
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import customtkinter as ctk

try:
    from gui.assets.styles import FONTS
except ImportError:
    FONTS = {"family": "Segoe UI", "size_sm": 11}

# ── Palette ────────────────────────────────────────────────────────────────
_BG      = "#1a1a1a"
_SURF    = "#212121"
_BORDER  = "#2a2a2a"
_TEXT    = "#dddddd"
_MUTED   = "#777777"
_GREEN   = "#4caf50"
_BLUE    = "#2196f3"
_YELLOW  = "#ffeb3b"
_ORANGE  = "#ff9800"
_RED     = "#f44336"
_PURPLE  = "#9c27b0"

# Data source definitions: (key, label, colour, training-weight note)
_SOURCES = [
    ("collected", "collected.jsonl",  _GREEN,  "Real agent conversations — highest signal"),
    ("train",     "train.jsonl",      _BLUE,   "Curated LocalAgent-style data"),
    ("alpaca",    "alpaca.jsonl",     _YELLOW, "General instruction following (Alpaca)"),
    ("code",      "code_alpaca.jsonl",_ORANGE, "Code instruction following (Code Alpaca)"),
    ("val",       "val_train.jsonl",  _PURPLE, "Validation split (excluded from training)"),
]

_TARGET_EXAMPLES = 100_000  # recommended LoRA minimum


class DataDashboard(ctk.CTkToplevel):
    """Training data composition dashboard."""

    def __init__(self, parent, project_root: Path):
        super().__init__(parent)
        self._root    = project_root
        self._data_dir = project_root / "training" / "data"
        self._collect_script = project_root / "training" / "collect_conversations.py"
        self._counts: dict[str, int] = {}
        self._mtimes: dict[str, float] = {}
        self._harvest_running = False

        self.title("📊 Training Data Dashboard")
        self.geometry("640x660")
        self.resizable(False, False)
        self.configure(fg_color=_BG)
        self.grab_set()

        self._build_ui()
        self._refresh_data()

    # ── Build UI ───────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        pad = {"padx": 16, "pady": (10, 0)}

        # ── Title ──
        ctk.CTkLabel(
            self,
            text="📊  Training Data Dashboard",
            font=(FONTS["family"], 16, "bold"),
            text_color="#ffffff",
        ).pack(anchor="w", padx=20, pady=(16, 2))
        ctk.CTkLabel(
            self,
            text="Visualises every training data source and their relative contribution.",
            font=(FONTS["family"], 12),
            text_color=_MUTED,
        ).pack(anchor="w", padx=20, pady=(0, 12))

        # ── Section 1: total counter ──
        total_frame = ctk.CTkFrame(self, fg_color=_SURF, corner_radius=10)
        total_frame.pack(fill="x", **pad)

        counter_row = ctk.CTkFrame(total_frame, fg_color="transparent")
        counter_row.pack(fill="x", padx=14, pady=10)

        self._total_label = ctk.CTkLabel(
            counter_row,
            text="—",
            font=(FONTS["family"], 28, "bold"),
            text_color=_GREEN,
        )
        self._total_label.pack(side="left")

        ctk.CTkLabel(
            counter_row,
            text=f"  total examples  (target ≥ {_TARGET_EXAMPLES:,})",
            font=(FONTS["family"], 13),
            text_color=_MUTED,
        ).pack(side="left", anchor="s", pady=(0, 4))

        self._target_label = ctk.CTkLabel(
            counter_row,
            text="",
            font=(FONTS["family"], 12),
            text_color=_MUTED,
        )
        self._target_label.pack(side="right", anchor="s", pady=(0, 4))

        # ── Section 2: bar chart ──
        chart_outer = ctk.CTkFrame(self, fg_color=_SURF, corner_radius=10)
        chart_outer.pack(fill="x", **pad)

        ctk.CTkLabel(
            chart_outer,
            text="Source Breakdown",
            font=(FONTS["family"], 13, "bold"),
            text_color=_TEXT,
        ).pack(anchor="w", padx=14, pady=(10, 6))

        self._chart_canvas = ctk.CTkCanvas(
            chart_outer,
            height=180,
            bg="#212121",
            highlightthickness=0,
        )
        self._chart_canvas.pack(fill="x", padx=14, pady=(0, 12))

        # ── Section 3: freshness indicator ──
        fresh_frame = ctk.CTkFrame(self, fg_color=_SURF, corner_radius=10)
        fresh_frame.pack(fill="x", **pad)

        fresh_row = ctk.CTkFrame(fresh_frame, fg_color="transparent")
        fresh_row.pack(fill="x", padx=14, pady=10)

        ctk.CTkLabel(
            fresh_row,
            text="collected.jsonl  last updated:",
            font=(FONTS["family"], 13),
            text_color=_TEXT,
        ).pack(side="left")

        self._fresh_label = ctk.CTkLabel(
            fresh_row,
            text="—",
            font=(FONTS["family"], 13, "bold"),
            text_color=_MUTED,
        )
        self._fresh_label.pack(side="left", padx=(8, 0))

        self._fresh_hint = ctk.CTkLabel(
            fresh_frame,
            text="",
            font=(FONTS["family"], 11),
            text_color=_MUTED,
            wraplength=580,
            anchor="w",
        )
        self._fresh_hint.pack(anchor="w", padx=14, pady=(0, 8))

        # ── Section 4: harvest ──
        harvest_frame = ctk.CTkFrame(self, fg_color=_SURF, corner_radius=10)
        harvest_frame.pack(fill="x", **pad)

        harvest_top = ctk.CTkFrame(harvest_frame, fg_color="transparent")
        harvest_top.pack(fill="x", padx=14, pady=(10, 6))

        self._harvest_btn = ctk.CTkButton(
            harvest_top,
            text="🌾  Harvest Now",
            height=36,
            font=(FONTS["family"], 13, "bold"),
            fg_color=_GREEN,
            hover_color="#388e3c",
            command=self._run_harvest,
        )
        self._harvest_btn.pack(side="left")

        self._harvest_status = ctk.CTkLabel(
            harvest_top,
            text="Scans agent sessions and adds new conversations to collected.jsonl",
            font=(FONTS["family"], 11),
            text_color=_MUTED,
        )
        self._harvest_status.pack(side="left", padx=(12, 0), anchor="w")

        self._log_box = ctk.CTkTextbox(
            harvest_frame,
            height=80,
            font=("Consolas", 10),
            fg_color="#111111",
            text_color=_MUTED,
            state="disabled",
        )
        self._log_box.pack(fill="x", padx=14, pady=(0, 10))

        # ── Refresh button ──
        ctk.CTkButton(
            self,
            text="↻  Refresh",
            height=30,
            font=(FONTS["family"], 12),
            fg_color="transparent",
            hover_color=_BORDER,
            text_color=_MUTED,
            command=self._refresh_data,
        ).pack(fill="x", padx=16, pady=(10, 12))

    # ── Data loading ────────────────────────────────────────────────────────

    def _load_counts(self) -> dict[str, int]:
        key_to_file = {
            "collected": "collected.jsonl",
            "train":     "train.jsonl",
            "alpaca":    "alpaca.jsonl",
            "code":      "code_alpaca.jsonl",
            "val":       "val_train.jsonl",
        }
        result: dict[str, int] = {}
        for key, fname in key_to_file.items():
            p = self._data_dir / fname
            if p.exists():
                try:
                    result[key] = sum(1 for _ in p.open(encoding="utf-8", errors="replace"))
                    self._mtimes[key] = p.stat().st_mtime
                except Exception:
                    result[key] = 0
            else:
                result[key] = 0
                self._mtimes[key] = 0.0
        return result

    def _refresh_data(self) -> None:
        def _worker():
            counts = self._load_counts()
            self.after(0, lambda: self._apply_data(counts))
        threading.Thread(target=_worker, daemon=True).start()

    def _apply_data(self, counts: dict[str, int]) -> None:
        self._counts = counts

        # Training total = everything except val
        train_total = sum(v for k, v in counts.items() if k != "val")
        grand_total  = sum(counts.values())

        # Update total counter
        self._total_label.configure(text=f"{train_total:,}")
        pct = min(100, int(train_total / _TARGET_EXAMPLES * 100))
        colour = _GREEN if pct >= 100 else (_ORANGE if pct >= 50 else _RED)
        self._total_label.configure(text_color=colour)
        self._target_label.configure(text=f"{pct}% of target")

        # Draw bar chart
        self._draw_chart(counts, grand_total)

        # Freshness
        mtime = self._mtimes.get("collected", 0)
        if mtime:
            dt = datetime.fromtimestamp(mtime)
            age_h = (time.time() - mtime) / 3600
            label_text = dt.strftime("%Y-%m-%d  %H:%M")
            if age_h < 1:
                colour = _GREEN; hint = "✅ Fresh — collected very recently."
            elif age_h < 24:
                colour = _ORANGE; hint = f"⚠️  Last harvest was {age_h:.0f} h ago. Use the agent to generate more real data."
            else:
                colour = _RED; hint = f"❌  No real data collected in {age_h/24:.0f} day(s). Open the GUI and have a conversation!"
            self._fresh_label.configure(text=label_text, text_color=colour)
            self._fresh_hint.configure(text=hint, text_color=colour)
        else:
            self._fresh_label.configure(text="file not found", text_color=_RED)
            self._fresh_hint.configure(text="Run training/prepare_dataset.py first.", text_color=_RED)

    # ── Bar chart ───────────────────────────────────────────────────────────

    def _draw_chart(self, counts: dict[str, int], grand_total: int) -> None:
        canvas = self._chart_canvas
        canvas.delete("all")

        # Wait until widget is realised so we have a real width
        canvas.update_idletasks()
        W = canvas.winfo_width() or 580
        H = 180

        bar_h   = 22
        label_w = 160
        count_w = 80
        bar_area_w = W - label_w - count_w - 20

        for i, (key, label, colour, _note) in enumerate(_SOURCES):
            count = counts.get(key, 0)
            y_top = 10 + i * (bar_h + 14)
            y_bot = y_top + bar_h

            # Source label (left)
            canvas.create_text(
                label_w - 8, y_top + bar_h // 2,
                text=label, anchor="e",
                fill=_TEXT,
                font=(FONTS["family"], 11),
            )

            # Bar background
            canvas.create_rectangle(
                label_w, y_top,
                label_w + bar_area_w, y_bot,
                fill="#2a2a2a", outline="",
            )

            # Bar fill
            if grand_total > 0:
                fill_w = max(2, int(bar_area_w * count / grand_total))
                canvas.create_rectangle(
                    label_w, y_top,
                    label_w + fill_w, y_bot,
                    fill=colour, outline="",
                )

            # Percentage text inside bar
            if grand_total > 0 and count > 0:
                pct = count / grand_total * 100
                pct_text = f"{pct:.1f}%"
                fill_w_for_text = max(2, int(bar_area_w * count / grand_total))
                text_x = label_w + fill_w_for_text // 2
                canvas.create_text(
                    text_x, y_top + bar_h // 2,
                    text=pct_text, anchor="center",
                    fill="#000000" if colour in (_YELLOW, _ORANGE) else "#ffffff",
                    font=(FONTS["family"], 10, "bold"),
                )

            # Count label (right)
            canvas.create_text(
                label_w + bar_area_w + 8, y_top + bar_h // 2,
                text=f"{count:,}",
                anchor="w",
                fill=colour,
                font=(FONTS["family"], 11, "bold"),
            )

    # ── Harvest ─────────────────────────────────────────────────────────────

    def _run_harvest(self) -> None:
        if self._harvest_running:
            return
        self._harvest_running = True
        self._harvest_btn.configure(state="disabled", text="⏳  Running…")
        self._harvest_status.configure(text="Scanning agent sessions…", text_color=_YELLOW)
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.configure(state="disabled")

        def _worker():
            python = sys.executable
            script = str(self._collect_script)
            try:
                proc = subprocess.run(
                    [python, script],
                    cwd=str(self._root),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                output = (proc.stdout + proc.stderr).strip() or "(no output)"
                success = proc.returncode == 0
            except FileNotFoundError:
                output = f"Script not found: {script}"
                success = False
            except subprocess.TimeoutExpired:
                output = "Harvest timed out after 60 s."
                success = False
            except Exception as exc:
                output = str(exc)
                success = False

            self.after(0, lambda: self._harvest_done(output, success))

        threading.Thread(target=_worker, daemon=True).start()

    def _harvest_done(self, output: str, success: bool) -> None:
        self._harvest_running = False
        self._harvest_btn.configure(state="normal", text="🌾  Harvest Now")
        colour = _GREEN if success else _RED
        status = "✅ Harvest complete" if success else "❌ Harvest failed"
        self._harvest_status.configure(text=status, text_color=colour)

        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.insert("end", output)
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

        # Refresh counts after harvest
        self._refresh_data()
