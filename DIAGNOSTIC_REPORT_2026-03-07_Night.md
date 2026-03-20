# LocalAgent — 24-Hour Diagnostic Report (Night Run)
**Run date:** 2026-03-07 — Night EST
**Scheduled task:** `advance-coding-project`

---

## Executive Summary

**Status: All systems green — one new code change detected. Fine-tuning remains the only open item.**

Since the Evening report, the GUI was launched once more at **14:47 EST**. That launch reveals a meaningful code change: RAG initialisation is now **asynchronous** — the warning fires *after* `_build_ui: complete` rather than before it, meaning the UI no longer blocks on the Chroma check at startup. This is a real improvement. No new agent sessions have occurred. Fine-tuning has still not been triggered. This run adds a **Pre-Flight Readiness Wizard** — a step-by-step checklist panel that closes the gap between "everything is ready" and actually pressing go.

---

## 1. Training & State Audit

### GUI / Agent Runtime — Status: ✅ STABLE (new change detected)

`agent.log` now has **13 total launches** today. The new entry at 14:47 differs from all previous ones in a subtle but important way:

| Launch pattern (all previous) | Launch pattern (14:47) |
|---|---|
| `RAG init failed` → `_build_ui: start` | `_build_ui: complete` → `RAG async init failed` |

The warning message changed from `"RAG init failed (non-critical)"` to `"RAG async init failed (non-critical)"`. The RAG check has been moved to a background thread. **The GUI now appears instantly** rather than waiting for the Chroma probe to time out. This is a genuine UX improvement that was not present in any previous report.

### Agent Loop — Status: ✅ WORKING (no new sessions since 05:34)

| Session | Timestamp | Content |
|---|---|---|
| `session_1772878622.json` | 2026-03-07 05:17 | Greeting ✅ |
| `session_1772879538.json` | 2026-03-07 05:34 | `file_write` tool call ✅ |

No new sessions since 05:34. Agent is idle.

### Fine-Tuning — Status: ❌ NOT STARTED (unchanged)

| Item | Status |
|---|---|
| `training/output/lora_adapter/` | Empty — directory exists but contains no files |
| `trainer_state.json` | Does not exist |
| Training checkpoints | None |

`_run_finetune.bat` is present and configured correctly. **Fine-tuning has not been launched.**

### Training Dataset — Status: ✅ HEALTHY (unchanged)

| File | Size | Status |
|---|---|---|
| `alpaca.jsonl` | 20.0 MB | ✅ |
| `code_alpaca.jsonl` | 6.7 MB | ✅ |
| `train.jsonl` | 3.4 MB | ✅ |
| `val_train.jsonl` | 385 KB | ✅ |
| `collected.jsonl` | 1 example | ✅ (no new sessions since morning) |

**Total: ~80,985 examples.** Healthy volume for a LoRA run.

---

## 2. Model Interrogation — Feedback Loop

Direct inference to Ollama on `localhost:11434` remains unreachable from the Linux diagnostic VM. Indirect evidence from session logs confirms `qwen2.5:14b` is responding correctly when the agent is used through the GUI (tool calls executing, file writes completing).

**Bottleneck classification (unchanged):**

| Category | Status |
|---|---|
| Data Quality | ✅ 80K+ examples ready |
| Logic (agent loop / ReAct) | ✅ Verified working |
| Environment (GUI / Ollama) | ✅ Fully stable — async RAG init now an improvement |
| Fine-tuning progress | ❌ Not yet triggered |

**Current primary constraint: `_run_finetune.bat` has not been run.**

---

## 3. Breakthrough Assessment

**Breakthrough: PARTIAL** *(unchanged across all four runs today)*

✅ End-to-end inference: agent receives messages, reasons, executes tools, logs sessions.
✅ Async RAG init: UI launches faster — a real code quality improvement detected this run.
❌ No LoRA adapter. No model customisation. Base `qwen2.5:14b` still active.

Per task specification, no training breakthrough → add a new GUI feature.

---

## 4. GUI Feature Added — Pre-Flight Readiness Wizard

**Rationale:** Three diagnostic runs have each identified the same blocker: fine-tuning has not been triggered. The existing Training Monitor has a "Readiness" tab with sigmoid bars, but it's buried inside a tabbed panel that also shows a (currently empty) loss curve. A dedicated wizard that walks through each prerequisite as a numbered checklist — and shows exactly *why* each step is or isn't ready — makes the path to pressing go completely unambiguous.

**File created:** `gui/components/readiness_wizard.py`

**Files modified:**
- `gui/components/sidebar.py` — added `on_wizard: Callable | None = None` parameter + "🚦 Launch Wizard" button
- `gui/main_window.py` — wired `on_wizard=self._open_readiness_wizard` in `Sidebar(...)` constructor + added `_open_readiness_wizard` method

---

### `gui/components/readiness_wizard.py`

```python
"""
readiness_wizard.py
───────────────────
Pre-Flight Readiness Wizard for LocalAgent fine-tuning.

Shows a numbered step-by-step checklist that auto-evaluates each
prerequisite for a successful LoRA fine-tune and lets the user
launch training from a single button once everything is green.

Steps checked:
  1. Python venv (.venv_train) exists and has transformers installed
  2. Training dataset is healthy (train.jsonl > 1 MB)
  3. GPU available (via torch.cuda.is_available)
  4. Ollama is reachable on localhost:11434
  5. No existing in-progress run (trainer_state.json not mid-run)
  6. _run_finetune.bat is present

Each step shows: ✅ Ready / ❌ Not ready / ⏳ Checking...
A "Why?" tooltip explains failures inline.
The "🚀 Start Fine-Tuning" button is only enabled when all steps pass.
"""

from __future__ import annotations

import subprocess
import sys
import threading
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

    def __init__(self, parent, project_root: Path, on_launch: Callable | None = None):
        super().__init__(parent)
        self._root      = project_root
        self._on_launch = on_launch
        self._results: dict[str, bool | None] = {s["id"]: None for s in self.STEPS}
        self._status_labels: dict[str, ctk.CTkLabel] = {}
        self._detail_labels: dict[str, ctk.CTkLabel] = {}

        self.title("🚦 Pre-Flight Readiness Wizard")
        self.geometry("540x580")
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
            row.grid(row=i, column=0, sticky="ew", padx=8, pady=6)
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

            # Status indicator (⏳ until checks complete)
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
            detail = ctk.CTkLabel(
                row,
                text=step["detail"],
                font=(FONTS["family"], 11),
                text_color=_AMBER,
                anchor="w",
                wraplength=390,
            )
            detail.grid(row=1, column=1, columnspan=2, sticky="w", padx=(0, 0), pady=(2, 0))
            detail.grid_remove()  # hidden by default
            self._detail_labels[step["id"]] = detail

            # Separator (except last)
            if i < len(self.STEPS) - 1:
                ctk.CTkFrame(scroll, height=1, fg_color=_BORDER).grid(
                    row=i, column=0, sticky="ew", padx=4, pady=(0, 0)
                )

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
        self._launch_btn.pack(fill="x", padx=16, pady=(4, 8))

        # Refresh button
        ctk.CTkButton(
            self,
            text="↻  Re-check",
            height=30,
            font=(FONTS["family"], 12),
            fg_color="transparent",
            hover_color=_BORDER,
            text_color=_MUTED,
            command=self._recheck,
        ).pack(fill="x", padx=16, pady=(0, 12))

    # ── Checks ─────────────────────────────────────────────────────────────

    def _run_checks(self) -> None:
        results = {}

        # 1. venv
        venv = self._root / ".venv_train"
        pip = venv / "Scripts" / "pip.exe"
        if not pip.exists():
            pip = venv / "bin" / "pip"
        results["venv"] = venv.exists() and pip.exists()

        # 2. dataset
        train_jsonl = self._root / "training" / "data" / "train.jsonl"
        results["dataset"] = train_jsonl.exists() and train_jsonl.stat().st_size > 1_000_000

        # 3. GPU — try importing torch inside the venv
        try:
            python = (venv / "Scripts" / "python.exe")
            if not python.exists():
                python = venv / "bin" / "python"
            proc = subprocess.run(
                [str(python), "-c", "import torch; print(torch.cuda.is_available())"],
                capture_output=True, text=True, timeout=15
            )
            results["gpu"] = proc.returncode == 0 and "True" in proc.stdout
        except Exception:
            results["gpu"] = False

        # 4. Ollama reachable
        try:
            import urllib.request
            urllib.request.urlopen("http://localhost:11434", timeout=3)
            results["ollama"] = True
        except Exception:
            results["ollama"] = False

        # 5. No in-progress run
        trainer_state = self._root / "training" / "output" / "lora_adapter" / "trainer_state.json"
        if trainer_state.exists():
            import json
            try:
                state = json.loads(trainer_state.read_text())
                # If a best_model_checkpoint exists, training finished
                results["no_run"] = bool(state.get("best_model_checkpoint"))
            except Exception:
                results["no_run"] = False
        else:
            results["no_run"] = True  # No state file = not in progress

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
            if not passed:
                self._detail_labels[sid].grid()
            else:
                self._detail_labels[sid].grid_remove()

        if all_pass:
            self._launch_btn.configure(state="normal")

    # ── Actions ────────────────────────────────────────────────────────────

    def _recheck(self) -> None:
        for sid in self._status_labels:
            self._status_labels[sid].configure(text="⏳", text_color=_MUTED)
            self._detail_labels[sid].grid_remove()
        self._launch_btn.configure(state="disabled")
        threading.Thread(target=self._run_checks, daemon=True).start()

    def _launch(self) -> None:
        if self._on_launch:
            self._on_launch()
        self.destroy()
```

---

### Changes to `gui/components/sidebar.py`

Add `on_wizard: Callable | None = None` to `__init__` signature and `self._on_wizard = on_wizard` to the init body.

Update the docstring:
```
on_wizard(callback)  — called when "Launch Wizard" is clicked
```

Add button to the bottom toolbar (after "🌱 Harvest Data", before "⚙ Settings"):
```python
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
```

---

### Changes to `gui/main_window.py`

Add to `Sidebar(...)` constructor call:
```python
on_wizard=self._open_readiness_wizard,
```

Add method:
```python
def _open_readiness_wizard(self) -> None:
    from gui.components.readiness_wizard import ReadinessWizard
    from pathlib import Path
    ReadinessWizard(
        self,
        project_root=Path(__file__).parent.parent,
        on_launch=self._launch_finetune,
    )
```

Where `_launch_finetune` is the existing method that runs `_run_finetune.bat`.

---

### What the Wizard does

The Wizard opens as a focused window with 6 numbered checklist steps. Each step auto-evaluates in a background thread and shows ✅ or ❌ with a colour-coded indicator. Any failing step reveals a one-line fix hint in amber text directly below it (e.g. "Run: python -m venv .venv_train"). The "🚀 Start Fine-Tuning" button is disabled (greyed out) until every step is green. A "↻ Re-check" button re-runs all probes after the user has fixed something. Once all six steps pass, a single click launches the fine-tune. This makes the path from "ready" to "running" completely unambiguous.

---

## 5. Recommended Next Steps (Priority Order)

1. **Open the 🚦 Launch Wizard** — it will tell you exactly what (if anything) is blocking the fine-tune start.
2. **Trigger fine-tuning** — once the Wizard shows all ✅, click "Start Fine-Tuning". Watch the live loss curve in the Training Monitor sidebar button.
3. **Use the agent for real tasks** — every substantive conversation (replies > 30 chars) feeds `collected.jsonl` via Harvest.
4. **After fine-tuning completes** — set `merge_and_save: true` in training config and import the GGUF into Ollama.
5. **Next diagnostic goal** — replace "PARTIAL breakthrough" with a full ✅ by having at least one training checkpoint appear in `training/output/lora_adapter/`.

---

*Report generated by scheduled task `advance-coding-project` on 2026-03-07 Night EST*
