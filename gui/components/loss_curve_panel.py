"""
loss_curve_panel.py
───────────────────
Training Loss Curve & Readiness Visualizer for LocalAgent.

Opens as a Toplevel window.  Two tabs:

  Tab 1 — Loss Curve
    • Reads trainer_state.json (written by HuggingFace Trainer every N steps).
    • Draws a live line chart of training loss + optional eval loss using the
      built-in CTk Canvas (no matplotlib dependency).
    • Auto-refreshes every 10 s while the panel is open.
    • Shows "Waiting for training to start…" when no data exists yet.

  Tab 2 — Training Readiness
    • Sigmoid-style confidence bars for each prerequisite:
        GPU detected, Ollama running, venv_train present,
        training data loaded, LoRA adapter output dir present.
    • Colour: green (1.0) → amber (0.5) → red (0.0) mapped through the
      logistic / sigmoid curve so partial states look natural.
    • One-click "Start Fine-Tuning" button that launches _run_finetune.bat
      (or finetune.py directly on Linux/Mac).

Usage (from main_window.py or a menu handler):
    from gui.components.loss_curve_panel import LossCurvePanel
    panel = LossCurvePanel(self, self._theme)
    panel.focus()
"""

from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import customtkinter as ctk
from gui.assets.styles import FONTS

ROOT = Path(__file__).resolve().parent.parent.parent   # …/LocalAgent

# ── Paths ─────────────────────────────────────────────────────
TRAINER_STATE   = ROOT / "training" / "output" / "lora_adapter" / "trainer_state.json"
VENV_TRAIN      = ROOT / ".venv_train"
FINETUNE_BAT    = ROOT / "_run_finetune.bat"
FINETUNE_PY     = ROOT / "training" / "finetune.py"
DATA_TRAIN      = ROOT / "training" / "data" / "train.jsonl"
ADAPTER_DIR     = ROOT / "training" / "output" / "lora_adapter"

REFRESH_MS = 10_000   # 10 seconds


# ── Sigmoid helper ────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    """Standard logistic function — maps any real to (0, 1)."""
    return 1.0 / (1.0 + math.exp(-x))


def _sigmoid_confidence(boolean_value: bool, strength: float = 8.0) -> float:
    """
    Map a True/False state through the sigmoid so the bar transitions
    smoothly.  strength controls how 'sharp' the boundary is.
    """
    return _sigmoid(strength if boolean_value else -strength)


def _lerp_color(t: float, low: str = "#e05252", mid: str = "#e0a832",
                high: str = "#52c47a") -> str:
    """Linearly interpolate between three hex colours for t in [0, 1]."""
    def _hex(c: str) -> tuple:
        c = c.lstrip("#")
        return tuple(int(c[i:i+2], 16) for i in (0, 2, 4))

    lo, mi, hi = _hex(low), _hex(mid), _hex(high)
    if t < 0.5:
        r, g, b = [int(lo[i] + (mi[i] - lo[i]) * t * 2) for i in range(3)]
    else:
        r, g, b = [int(mi[i] + (hi[i] - mi[i]) * (t - 0.5) * 2) for i in range(3)]
    return f"#{r:02x}{g:02x}{b:02x}"


# ── Check helpers ─────────────────────────────────────────────

def _has_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=4
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except Exception:
        return False


def _ollama_running() -> bool:
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _venv_train_ok() -> bool:
    return (VENV_TRAIN / "Scripts" / "python.exe").exists() or \
           (VENV_TRAIN / "bin" / "python").exists()


def _training_data_ok() -> bool:
    return DATA_TRAIN.exists() and DATA_TRAIN.stat().st_size > 1024


def _adapter_exists() -> bool:
    return (ADAPTER_DIR / "adapter_config.json").exists()


# ── Main Panel ────────────────────────────────────────────────

class LossCurvePanel(ctk.CTkToplevel):
    """Loss curve viewer and training readiness checker."""

    def __init__(self, parent, theme: dict):
        super().__init__(parent)
        self._theme   = theme
        self._running = True
        self._history: list[dict] = []   # parsed log_history from trainer_state.json

        self.title("📈  Training — Loss Curve & Readiness")
        self.geometry("720x520")
        self.minsize(640, 460)
        self.configure(fg_color=theme.get("bg_app", "#0d0d0d"))
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._start_refresh_loop()

    # ── Build ─────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Header
        hdr = ctk.CTkFrame(self, fg_color=self._theme.get("bg_header", "#0d0d0d"),
                           corner_radius=0, height=48)
        hdr.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(
            hdr,
            text="📈  Training Monitor",
            font=(FONTS["family"], FONTS["size_lg"], "bold"),
            text_color=self._theme.get("accent", "#4a9eff"),
        ).grid(row=0, column=0, padx=16, pady=10, sticky="w")

        # Tabs
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=self._theme.get("bg_sidebar", "#141414"),
            segmented_button_fg_color=self._theme.get("surface", "#1e1e1e"),
            segmented_button_selected_color=self._theme.get("accent", "#4a9eff"),
            segmented_button_unselected_color=self._theme.get("surface", "#1e1e1e"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            corner_radius=8,
        )
        self._tabs.grid(row=1, column=0, sticky="nsew", padx=12, pady=(6, 0))

        for tab_name in ("📉 Loss Curve", "✅ Readiness"):
            self._tabs.add(tab_name)

        self._build_loss_tab()
        self._build_readiness_tab()

        # Footer
        foot = ctk.CTkFrame(self, fg_color="transparent", height=44)
        foot.grid(row=2, column=0, sticky="ew", padx=12, pady=6)
        foot.grid_columnconfigure(0, weight=1)
        self._status_lbl = ctk.CTkLabel(
            foot, text="Waiting for data…",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._status_lbl.grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            foot, text="Refresh Now", width=110, height=30,
            fg_color=self._theme.get("surface", "#1e1e1e"),
            hover_color=self._theme.get("surface_hover", "#2a2a2a"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            command=self._refresh,
        ).grid(row=0, column=1, padx=(6, 0))

    # ── Loss Curve Tab ────────────────────────────────────────

    def _build_loss_tab(self):
        tab = self._tabs.tab("📉 Loss Curve")
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        self._canvas = ctk.CTkCanvas(
            tab,
            bg=self._theme.get("bg_sidebar", "#141414"),
            highlightthickness=0,
        )
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self._canvas.bind("<Configure>", lambda _: self._draw_loss_curve())

    def _draw_loss_curve(self):
        c = self._canvas
        c.delete("all")
        W = c.winfo_width()
        H = c.winfo_height()
        if W < 20 or H < 20:
            return

        PAD = 48
        bg   = self._theme.get("bg_sidebar", "#141414")
        grid = self._theme.get("text_muted", "#333333")
        acc  = self._theme.get("accent", "#4a9eff")
        eval_col = "#e07850"
        txt  = self._theme.get("text_secondary", "#888888")
        font = (FONTS["family"], 9)

        # Filter train/eval losses
        train_pts = [(e["step"], e["loss"])
                     for e in self._history if "loss" in e and "step" in e]
        eval_pts  = [(e["step"], e["eval_loss"])
                     for e in self._history if "eval_loss" in e and "step" in e]

        if not train_pts:
            c.create_text(W // 2, H // 2, text="⏳  Waiting for training to start…",
                          fill=txt, font=(FONTS["family"], FONTS["size_base"]))
            return

        all_steps  = [p[0] for p in train_pts + eval_pts]
        all_losses = [p[1] for p in train_pts + eval_pts]
        min_s, max_s = min(all_steps),  max(all_steps)  or 1
        min_l, max_l = min(all_losses), max(all_losses)
        loss_range   = max(max_l - min_l, 0.01)

        def sx(step):
            return PAD + (step - min_s) / (max_s - min_s + 1e-9) * (W - PAD * 2)

        def sy(loss):
            return (PAD + (1.0 - (loss - min_l) / loss_range) * (H - PAD * 2))

        # Grid lines
        for i in range(5):
            y = PAD + i * (H - PAD * 2) / 4
            c.create_line(PAD, y, W - PAD, y, fill=grid, dash=(3, 5))
            lv = max_l - i * loss_range / 4
            c.create_text(PAD - 6, y, text=f"{lv:.3f}", anchor="e", fill=txt, font=font)

        # Axes
        c.create_line(PAD, PAD, PAD, H - PAD, fill=txt, width=1)
        c.create_line(PAD, H - PAD, W - PAD, H - PAD, fill=txt, width=1)

        # Axis labels
        c.create_text(W // 2, H - 10, text="Training Step", fill=txt, font=font)
        c.create_text(12, H // 2, text="Loss", fill=txt, font=font, angle=90)

        # Step labels
        n_xticks = min(6, len(train_pts))
        step_pts = [train_pts[int(i * (len(train_pts) - 1) / max(n_xticks - 1, 1))]
                    for i in range(n_xticks)]
        for s, _ in step_pts:
            c.create_text(sx(s), H - PAD + 12, text=str(s), fill=txt, font=font)

        # Train loss line
        if len(train_pts) >= 2:
            coords = []
            for s, l in train_pts:
                coords += [sx(s), sy(l)]
            c.create_line(*coords, fill=acc, width=2, smooth=True)

        # Eval loss line
        if len(eval_pts) >= 2:
            coords = []
            for s, l in eval_pts:
                coords += [sx(s), sy(l)]
            c.create_line(*coords, fill=eval_col, width=2, smooth=True, dash=(6, 3))

        # Legend
        c.create_line(W - PAD - 80, PAD + 8, W - PAD - 56, PAD + 8, fill=acc, width=2)
        c.create_text(W - PAD - 52, PAD + 8, text="train", anchor="w", fill=txt, font=font)
        if eval_pts:
            c.create_line(W - PAD - 80, PAD + 22, W - PAD - 56, PAD + 22,
                          fill=eval_col, width=2, dash=(6, 3))
            c.create_text(W - PAD - 52, PAD + 22, text="eval", anchor="w",
                          fill=txt, font=font)

        # Latest loss annotation
        _, last_loss = train_pts[-1]
        c.create_text(
            W - PAD, PAD, anchor="ne",
            text=f"Latest loss: {last_loss:.4f}",
            fill=acc, font=(FONTS["family"], FONTS["size_sm"], "bold"),
        )

    # ── Readiness Tab ─────────────────────────────────────────

    def _build_readiness_tab(self):
        tab = self._tabs.tab("✅ Readiness")
        tab.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            tab,
            text="Fine-tuning prerequisites — sigmoid confidence score",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        ).grid(row=0, column=0, padx=16, pady=(14, 4), sticky="w")

        self._bar_frame = ctk.CTkScrollableFrame(
            tab, fg_color="transparent",
        )
        self._bar_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        tab.grid_rowconfigure(1, weight=1)
        self._bar_frame.grid_columnconfigure(0, weight=1)

        self._bar_rows: list[dict] = []   # {label, bar, pct_label, status_lbl}
        checks = [
            ("GPU / CUDA detected",          _has_gpu,          "Required for fast training — CPU works but is ~100× slower"),
            ("Ollama backend running",        _ollama_running,   "Needed for inference — start with: ollama serve"),
            ("Training venv present",         _venv_train_ok,    f"Expected at: {VENV_TRAIN.name}/"),
            ("Training dataset ready",        _training_data_ok, f"{DATA_TRAIN.name} — must be > 1 KB"),
            ("LoRA adapter output exists",    _adapter_exists,   "Populated after first successful training run"),
        ]
        for i, (label, _, hint) in enumerate(checks):
            row = ctk.CTkFrame(self._bar_frame, fg_color=self._theme.get("surface", "#1e1e1e"),
                               corner_radius=8)
            row.grid(row=i, column=0, sticky="ew", pady=4, padx=4)
            row.grid_columnconfigure(1, weight=1)

            name_lbl = ctk.CTkLabel(row, text=label,
                                    font=(FONTS["family"], FONTS["size_base"], "bold"),
                                    text_color=self._theme.get("text_primary", "#f0f0f0"),
                                    width=220, anchor="w")
            name_lbl.grid(row=0, column=0, padx=(12, 8), pady=(8, 2), sticky="w")

            bar_bg = ctk.CTkFrame(row, fg_color=self._theme.get("bg_app", "#0d0d0d"),
                                  corner_radius=4, height=14)
            bar_bg.grid(row=0, column=1, padx=(0, 8), pady=(8, 2), sticky="ew")
            bar_bg.grid_columnconfigure(0, weight=1)
            bar_bg.grid_propagate(False)

            bar_fill = ctk.CTkFrame(bar_bg, corner_radius=4, height=14,
                                    fg_color="#555555")
            bar_fill.place(x=0, y=0, relheight=1.0, relwidth=0.0)

            pct_lbl = ctk.CTkLabel(row, text="—%",
                                   font=(FONTS["family"], FONTS["size_sm"]),
                                   text_color=self._theme.get("text_muted", "#555555"),
                                   width=40)
            pct_lbl.grid(row=0, column=2, padx=(0, 12), pady=(8, 2))

            hint_lbl = ctk.CTkLabel(row, text=hint,
                                    font=(FONTS["family"], 10),
                                    text_color=self._theme.get("text_muted", "#555555"),
                                    anchor="w")
            hint_lbl.grid(row=1, column=0, columnspan=3, padx=12, pady=(0, 8), sticky="w")

            self._bar_rows.append({
                "check_fn": checks[i][1],
                "bar":      bar_fill,
                "pct":      pct_lbl,
                "bg":       bar_bg,
            })

        # Start button
        btn_frame = ctk.CTkFrame(tab, fg_color="transparent")
        btn_frame.grid(row=2, column=0, padx=12, pady=10, sticky="ew")
        btn_frame.grid_columnconfigure(0, weight=1)

        self._start_btn = ctk.CTkButton(
            btn_frame,
            text="🚀  Start Fine-Tuning",
            height=38,
            font=(FONTS["family"], FONTS["size_base"], "bold"),
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#3a8eef"),
            command=self._launch_training,
        )
        self._start_btn.grid(row=0, column=0, sticky="ew")

        self._train_status = ctk.CTkLabel(
            btn_frame, text="",
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_muted", "#555555"),
        )
        self._train_status.grid(row=1, column=0, pady=(4, 0))

    def _update_readiness_bars(self):
        """Re-evaluate each check and animate bars through sigmoid values."""
        for row in self._bar_rows:
            result = False
            try:
                result = row["check_fn"]()
            except Exception:
                pass

            score = _sigmoid_confidence(result)
            color = _lerp_color(score)
            pct   = int(score * 100)

            # Clamp to avoid tiny floating rounding
            rel = max(0.0, min(1.0, score))

            try:
                row["bar"].place_configure(relwidth=rel)
                row["bar"].configure(fg_color=color)
                row["pct"].configure(text=f"{pct}%", text_color=color)
            except Exception:
                pass

    def _launch_training(self):
        """Launch the fine-tuning script."""
        self._start_btn.configure(state="disabled", text="⏳  Launching…")
        self._train_status.configure(text="Starting training process…")

        def _run():
            try:
                if FINETUNE_BAT.exists() and sys.platform == "win32":
                    subprocess.Popen(
                        ["cmd", "/c", str(FINETUNE_BAT)],
                        creationflags=subprocess.CREATE_NEW_CONSOLE,
                    )
                else:
                    venv_py = (VENV_TRAIN / "bin" / "python")
                    if not venv_py.exists():
                        venv_py = (VENV_TRAIN / "Scripts" / "python.exe")
                    py = str(venv_py) if venv_py.exists() else sys.executable
                    subprocess.Popen(
                        [py, str(FINETUNE_PY)],
                        cwd=str(ROOT),
                    )
                self.after(0, lambda: self._train_status.configure(
                    text="✅  Training launched — switch to Loss Curve tab to monitor."
                ))
            except Exception as exc:
                self.after(0, lambda: self._train_status.configure(
                    text=f"❌  Failed to launch: {exc}"
                ))
            finally:
                self.after(0, lambda: self._start_btn.configure(
                    state="normal", text="🚀  Start Fine-Tuning"
                ))

        threading.Thread(target=_run, daemon=True).start()

    # ── Data refresh ──────────────────────────────────────────

    def _load_trainer_state(self):
        """Read trainer_state.json and return log_history list."""
        if not TRAINER_STATE.exists():
            return []
        try:
            data = json.loads(TRAINER_STATE.read_text(encoding="utf-8"))
            return data.get("log_history", [])
        except Exception:
            return []

    def _refresh(self):
        self._history = self._load_trainer_state()
        self._draw_loss_curve()
        self._update_readiness_bars()
        ts = time.strftime("%H:%M:%S")
        n  = len([e for e in self._history if "loss" in e])
        msg = f"Last refreshed {ts} — {n} training step(s) logged"
        if not n:
            msg = f"Last refreshed {ts} — no training data yet"
        self._status_lbl.configure(text=msg)

    def _start_refresh_loop(self):
        self._refresh()

        def _loop():
            while self._running:
                time.sleep(REFRESH_MS / 1000)
                if self._running:
                    try:
                        self.after(0, self._refresh)
                    except Exception:
                        break

        threading.Thread(target=_loop, daemon=True).start()

    # ── Close ─────────────────────────────────────────────────

    def _on_close(self):
        self._running = False
        self.destroy()
