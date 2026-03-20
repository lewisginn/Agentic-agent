"""
readiness_wizard.py
───────────────────
Pre-Flight Readiness Wizard for LocalAgent fine-tuning.

Shows a numbered step-by-step checklist that auto-evaluates each
prerequisite for a successful LoRA fine-tune and lets the user
launch training from a single button once everything is green.

Steps checked:
  1. Python venv (.venv_train) exists and pip is present
  2. Training dataset is healthy (train.jsonl > 1 MB)
  3. GPU available (via torch.cuda.is_available in the training venv)
  4. Ollama is reachable on localhost:11434
  5. No existing in-progress run (trainer_state.json not mid-run)
  6. _run_finetune.bat is present

Each step shows: ✅ Ready / ❌ Not ready / ⏳ Checking...
A fix hint is shown inline beneath any failing step.
The "🚀 Start Fine-Tuning" button is only enabled when all steps pass.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Callable

import customtkinter as ctk

from gui.assets.styles import FONTS

# ── Colours ────────────────────────────────────────────────────────────────
_GREEN  = "#4caf50"
_AMBER  = "#ff9800"
_RED    = "#f44336"
_MUTED  = "#888888"
_BG     = "#1a1a1a"
_SURF   = "#212121"
_BORDER = "#2a2a2a"


class ReadinessWizard(ctk.CTkToplevel):
    """
    Modal-style top-level window showing the fine-tune pre-flight checklist.
    """

    STEPS = [
        {
            "id": "venv",
            "label": "Training venv (.venv_train) exists",
            "detail": "Run:  python -m venv .venv_train  then  pip install -r requirements_training.txt",
        },
        {
            "id": "dataset",
            "label": "Training dataset is ready (train.jsonl > 1 MB)",
            "detail": "Run:  python training/prepare_dataset.py  to merge and shuffle all data sources.",
        },
        {
            "id": "gpu",
            "label": "CUDA GPU detected by PyTorch",
            "detail": "A GPU is strongly recommended. CPU training will be extremely slow on a 14B model.",
        },
        {
            "id": "ollama",
            "label": "Ollama is reachable on localhost:11434",
            "detail": "Start Ollama with:  ollama serve  (or launch from the Ollama tray icon).",
        },
        {
            "id": "no_run",
            "label": "No training run already in progress",
            "detail": "trainer_state.json exists and shows an incomplete run. Wait for it to finish or delete it to reset.",
        },
        {
            "id": "bat",
            "label": "_run_finetune.bat is present",
            "detail": "The launch script is missing. Re-clone the repository or restore _run_finetune.bat.",
        },
    ]

    def __init__(
        self,
        parent,
        project_root: Path,
        on_launch: Callable | None = None,
    ):
        super().__init__(parent)
        self._root      = project_root
        self._on_launch = on_launch
        self._results: dict[str, bool | None] = {s["id"]: None for s in self.STEPS}
        self._status_labels: dict[str, ctk.CTkLabel] = {}
        self._detail_labels: dict[str, ctk.CTkLabel] = {}

        self.title("🚦 Pre-Flight Readiness Wizard")
        self.geometry("540x600")
        self.resizable(False, False)
        self.configure(fg_color=_BG)
        self.grab_set()

        self._build_ui()
        threading.Thread(target=self._run_checks, daemon=True).start()

    # ── Build ──────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # Title
        ctk.CTkLabel(
            self,
            text="🚦  Pre-Flight Readiness Wizard",
            font=(FONTS["family"], 16, "bold"),
            text_color="#ffffff",
        ).pack(anchor="w", padx=20, pady=(18, 4))

        ctk.CTkLabel(
            self,
            text="All steps must be ✅ before fine-tuning can start.",
            font=(FONTS["family"], 12),
            text_color=_MUTED,
        ).pack(anchor="w", padx=20, pady=(0, 14))

        # Scrollable step list
        scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=_SURF,
            corner_radius=10,
        )
        scroll.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        scroll.grid_columnconfigure(0, weight=1)

        for i, step in enumerate(self.STEPS):
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.grid(row=i * 2, column=0, sticky="ew", padx=8, pady=(8, 0))
            row.grid_columnconfigure(1, weight=1)

            # Step number
            ctk.CTkLabel(
                row,
                text=f"{i + 1}.",
                width=24,
                font=(FONTS["family"], 13, "bold"),
                text_color=_MUTED,
                anchor="e",
            ).grid(row=0, column=0, sticky="e", padx=(0, 8))

            # Step label
            ctk.CTkLabel(
                row,
                text=step["label"],
                font=(FONTS["family"], 13),
                text_color="#dddddd",
                anchor="w",
                wraplength=340,
            ).grid(row=0, column=1, sticky="w")

            # Status indicator
            status = ctk.CTkLabel(
                row,
                text="⏳",
                font=(FONTS["family"], 15),
                width=28,
                anchor="center",
            )
            status.grid(row=0, column=2, sticky="e", padx=(8, 0))
            self._status_labels[step["id"]] = status

            # Detail / fix hint (hidden until failure)
            detail_row = ctk.CTkFrame(scroll, fg_color="transparent")
            detail_row.grid(row=i * 2, column=0, sticky="ew", padx=(48, 8), pady=(0, 4))
            detail_row.grid_columnconfigure(0, weight=1)
            detail_row.grid_remove()

            detail = ctk.CTkLabel(
                detail_row,
                text=step["detail"],
                font=(FONTS["family"], 11),
                text_color=_AMBER,
                anchor="w",
                wraplength=420,
                justify="left",
            )
            detail.grid(row=0, column=0, sticky="w")
            self._detail_labels[step["id"]] = detail_row  # store the frame, not label

            # Separator
            if i < len(self.STEPS) - 1:
                ctk.CTkFrame(
                    scroll, height=1, fg_color=_BORDER
                ).grid(row=i * 2 + 1, column=0, sticky="ew", padx=4, pady=2)

        # Launch button
        self._launch_btn = ctk.CTkButton(
            self,
            text="🚀  Start Fine-Tuning",
            height=42,
            font=(FONTS["family"], 14, "bold"),
            fg_color=_GREEN,
            hover_color="#388e3c",
            state="disabled",
            command=self._launch,
        )
        self._launch_btn.pack(fill="x", padx=16, pady=(4, 6))

        # Re-check button
        ctk.CTkButton(
            self,
            text="↻  Re-check all steps",
            height=30,
            font=(FONTS["family"], 12),
            fg_color="transparent",
            hover_color=_BORDER,
            text_color=_MUTED,
            command=self._recheck,
        ).pack(fill="x", padx=16, pady=(0, 14))

    # ── Checks ─────────────────────────────────────────────────────────────

    def _run_checks(self) -> None:
        results: dict[str, bool] = {}

        # 1. venv
        venv = self._root / ".venv_train"
        pip_win = venv / "Scripts" / "pip.exe"
        pip_unix = venv / "bin" / "pip"
        results["venv"] = venv.exists() and (pip_win.exists() or pip_unix.exists())

        # 2. dataset
        train_jsonl = self._root / "training" / "data" / "train.jsonl"
        results["dataset"] = (
            train_jsonl.exists() and train_jsonl.stat().st_size > 1_000_000
        )

        # 3. GPU — probe via the training venv's Python
        try:
            python = venv / "Scripts" / "python.exe"
            if not python.exists():
                python = venv / "bin" / "python"
            proc = subprocess.run(
                [str(python), "-c", "import torch; print(torch.cuda.is_available())"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            results["gpu"] = proc.returncode == 0 and "True" in proc.stdout
        except Exception:
            results["gpu"] = False

        # 4. Ollama reachable
        try:
            urllib.request.urlopen("http://localhost:11434", timeout=3)
            results["ollama"] = True
        except Exception:
            results["ollama"] = False

        # 5. No in-progress training run
        trainer_state = (
            self._root / "training" / "output" / "lora_adapter" / "trainer_state.json"
        )
        if trainer_state.exists():
            try:
                state = json.loads(trainer_state.read_text(encoding="utf-8"))
                # best_model_checkpoint is only set when training has completed
                results["no_run"] = bool(state.get("best_model_checkpoint"))
            except Exception:
                results["no_run"] = False
        else:
            results["no_run"] = True  # No state file → not in progress

        # 6. _run_finetune.bat present
        results["bat"] = (self._root / "_run_finetune.bat").exists()

        self._results = results
        self.after(0, self._apply_results)

    def _apply_results(self) -> None:
        all_pass = True
        for step in self.STEPS:
            sid    = step["id"]
            passed = self._results.get(sid, False)
            if not passed:
                all_pass = False

            icon  = "✅" if passed else "❌"
            color = _GREEN if passed else _RED
            self._status_labels[sid].configure(text=icon, text_color=color)

            detail_frame = self._detail_labels[sid]
            if not passed:
                detail_frame.grid()
            else:
                detail_frame.grid_remove()

        self._launch_btn.configure(
            state="normal" if all_pass else "disabled",
            fg_color=_GREEN if all_pass else "#555555",
        )

    # ── Actions ────────────────────────────────────────────────────────────

    def _recheck(self) -> None:
        for sid in self._status_labels:
            self._status_labels[sid].configure(text="⏳", text_color=_MUTED)
            self._detail_labels[sid].grid_remove()
        self._launch_btn.configure(state="disabled", fg_color="#555555")
        threading.Thread(target=self._run_checks, daemon=True).start()

    def _launch(self) -> None:
        if self._on_launch:
            self._on_launch()
        self.destroy()
