"""
diagnostics_panel.py
────────────────────
Environment & Model Health Diagnostics Panel for LocalAgent.

Surfaces the most common failure modes at a glance:
  • Dependency health  — which Python packages are installed / missing
  • Ollama connection  — live ping + latency + available models
  • Training state     — dataset stats, adapter presence, last training run
  • Agent loop control — manual stop/override toggle for the ReAct loop
  • Inference probe    — one-shot "health check" prompt to confirm the LLM
                         is responding correctly

Designed to be opened as a top-level CTk window (like TrainingPanel) via
  from gui.components.diagnostics_panel import DiagnosticsPanel
  panel = DiagnosticsPanel(parent, theme)
  panel.focus()
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import customtkinter as ctk

from gui.assets.styles import DARK, FONTS, LAYOUT

# ── Constants ─────────────────────────────────────────────────

REQUIRED_PACKAGES = [
    ("customtkinter",       "CustomTkinter GUI"),
    ("ollama",              "Ollama Python client"),
    ("chromadb",            "ChromaDB vector store"),
    ("sentence_transformers","Embedding model"),
    ("yaml",                "YAML config parser"),
    ("requests",            "HTTP requests"),
    ("tiktoken",            "Token counter"),
    ("tkinterdnd2",         "Drag-and-drop support"),
]

TRAINING_PACKAGES = [
    ("unsloth",             "Unsloth fast fine-tuner"),
    ("transformers",        "HuggingFace Transformers"),
    ("trl",                 "TRL SFT trainer"),
    ("peft",                "LoRA / PEFT adapters"),
    ("datasets",            "HuggingFace Datasets"),
    ("bitsandbytes",        "4-bit quantisation"),
    ("torch",               "PyTorch"),
]

# Palette key names — all hex values live in gui/assets/styles.py.
# The DiagnosticsPanel resolves these via self._c(key) at runtime so
# the correct color is used for whichever theme (dark/light) is active.
_CK_OK    = "success"
_CK_WARN  = "warning"
_CK_ERR   = "danger"
_CK_MUTED = "text_muted"
_CK_ACCT  = "accent"


# ── Helper ────────────────────────────────────────────────────

def _check_package(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def _ping_ollama(base_url: str = "http://localhost:11434") -> tuple[bool, float, list[str]]:
    """Returns (connected, latency_ms, model_names)."""
    try:
        import requests
        t0 = time.perf_counter()
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        latency = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            return True, latency, models
        return False, 0.0, []
    except Exception:
        return False, 0.0, []


def _probe_inference(base_url: str, model: str) -> tuple[bool, str]:
    """Send a minimal health-check prompt. Returns (ok, response_text)."""
    try:
        import requests
        payload = {
            "model": model,
            "prompt": "Reply with one word: healthy",
            "stream": False,
        }
        r = requests.post(f"{base_url}/api/generate", json=payload, timeout=30)
        if r.status_code == 200:
            text = r.json().get("response", "").strip()
            return True, text
        return False, f"HTTP {r.status_code}"
    except Exception as e:
        return False, str(e)


def _get_training_data_stats() -> dict:
    root = Path(__file__).parents[2]
    data_dir = root / "training" / "data"
    adapter_dir = root / "training" / "output" / "lora_adapter"
    stats = {
        "datasets": [],
        "adapter_exists": adapter_dir.exists(),
        "adapter_path": str(adapter_dir) if adapter_dir.exists() else None,
    }
    if data_dir.exists():
        for f in sorted(data_dir.glob("*.jsonl")):
            try:
                with open(f, encoding="utf-8") as fh:
                    lines = [l for l in fh if l.strip()]
                stats["datasets"].append({
                    "name": f.name,
                    "records": len(lines),
                    "size_mb": round(f.stat().st_size / 1_048_576, 1),
                })
            except Exception:
                pass
    return stats


# ── Main Panel ────────────────────────────────────────────────

class DiagnosticsPanel(ctk.CTkToplevel):
    """
    Top-level window showing a full environment + model health dashboard.
    """

    def __init__(self, parent, theme: dict | None = None):
        super().__init__(parent)
        self._theme   = theme or DARK
        self._cfg     = self._load_cfg()
        self._base_url = self._cfg.get("llm", {}).get("base_url", "http://localhost:11434")
        self._model    = self._cfg.get("llm", {}).get("model", "llama3:8b")
        self._stop_flag: Optional[threading.Event] = None   # injected by MainWindow

        self.title("LocalAgent — Diagnostics")
        self.geometry("820x680")
        self.minsize(700, 500)
        self.configure(fg_color=self._theme.get("bg", "#141414"))
        self.resizable(True, True)

        self._build_ui()
        self.after(200, self._run_all_checks)

    def _c(self, key: str) -> str:
        """Resolve a palette key to a hex color string from the active theme."""
        return self._theme.get(key, DARK.get(key, "#888888"))

    # Color properties — all hex values live in styles.py DARK/LIGHT.
    # Components use self.COLOR_OK etc. which resolve through the active theme.
    @property
    def COLOR_OK(self):    return self._c(_CK_OK)
    @property
    def COLOR_WARN(self):  return self._c(_CK_WARN)
    @property
    def COLOR_ERR(self):   return self._c(_CK_ERR)
    @property
    def COLOR_MUTED(self): return self._c(_CK_MUTED)
    @property
    def COLOR_ACCENT(self):return self._c(_CK_ACCT)

    # ── Config helper ─────────────────────────────────────────

    def _load_cfg(self) -> dict:
        try:
            import yaml
            cfg_path = Path(__file__).parents[2] / "config" / "config.yaml"
            with open(cfg_path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}

    # ── UI Construction ───────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        hdr = ctk.CTkFrame(self, fg_color=self._theme.get("bg_header", "#0d0d0d"),
                           corner_radius=0, height=52)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hdr, text="⚕  Diagnostics & Environment Health",
            font=(FONTS["family"], 15, "bold"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            anchor="w",
        ).grid(row=0, column=0, padx=14, pady=14, sticky="w")

        self._refresh_btn = ctk.CTkButton(
            hdr, text="↺ Re-run checks", width=130, height=30,
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self._run_all_checks,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#3a8eef"),
        )
        self._refresh_btn.grid(row=0, column=1, padx=12, pady=10, sticky="e")

        # Tab view
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=self._theme.get("bg_panel", "#1a1a1a"),
            segmented_button_fg_color=self._theme.get("bg_header", "#0d0d0d"),
            segmented_button_selected_color=self._theme.get("accent", "#4a9eff"),
            segmented_button_selected_hover_color=self._theme.get("accent_hover", "#3a8eef"),
            segmented_button_unselected_color=self._theme.get("bg_header", "#0d0d0d"),
            segmented_button_unselected_hover_color=self._theme.get("bg_hover", "#2a2a2a"),
        )
        self._tabs.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        self._tabs.add("Environment")
        self._tabs.add("Ollama")
        self._tabs.add("Training Data")
        self._tabs.add("Agent Control")

        self._build_env_tab()
        self._build_ollama_tab()
        self._build_data_tab()
        self._build_control_tab()

    # ── Tab: Environment ──────────────────────────────────────

    def _build_env_tab(self):
        tab = self._tabs.tab("Environment")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(tab, text="Core Runtime Packages",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=0, column=0, sticky="w", padx=6, pady=(8, 2))

        self._env_frame = ctk.CTkScrollableFrame(
            tab, fg_color=self._theme.get("bg", "#141414"), corner_radius=6)
        self._env_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))
        self._env_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(tab, text="Training / Fine-Tuning Packages",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=2, column=0, sticky="w", padx=6, pady=(8, 2))

        self._train_pkg_frame = ctk.CTkScrollableFrame(
            tab, fg_color=self._theme.get("bg", "#141414"), corner_radius=6)
        self._train_pkg_frame.grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 6))
        self._train_pkg_frame.grid_columnconfigure(1, weight=1)

    def _populate_env_tab(self):
        for widget in self._env_frame.winfo_children():
            widget.destroy()
        for widget in self._train_pkg_frame.winfo_children():
            widget.destroy()

        def _row(parent, row_i, pkg, label, ok):
            dot_color = self.COLOR_OK if ok else self.COLOR_ERR
            dot_txt   = "●" if ok else "✗"
            status    = "installed" if ok else "MISSING"
            s_color   = self.COLOR_OK if ok else self.COLOR_ERR
            ctk.CTkLabel(parent, text=dot_txt, text_color=dot_color,
                         font=(FONTS["family"], FONTS["size_sm"]),
                         width=20).grid(row=row_i, column=0, padx=(6,4), pady=2, sticky="w")
            ctk.CTkLabel(parent, text=label,
                         font=(FONTS["family_mono"], FONTS["size_sm"]),
                         text_color=self._theme.get("text_primary", "#f0f0f0"),
                         anchor="w").grid(row=row_i, column=1, padx=2, pady=2, sticky="w")
            ctk.CTkLabel(parent, text=f"[{pkg}]",
                         font=(FONTS["family_mono"], FONTS["size_xs"]),
                         text_color=self.COLOR_MUTED,
                         anchor="w").grid(row=row_i, column=2, padx=(0,10), pady=2, sticky="w")
            ctk.CTkLabel(parent, text=status, text_color=s_color,
                         font=(FONTS["family"], FONTS["size_xs"])).grid(
                             row=row_i, column=3, padx=(0,6), pady=2, sticky="e")

        for i, (pkg, label) in enumerate(REQUIRED_PACKAGES):
            ok = _check_package(pkg)
            _row(self._env_frame, i, pkg, label, ok)

        for i, (pkg, label) in enumerate(TRAINING_PACKAGES):
            ok = _check_package(pkg)
            _row(self._train_pkg_frame, i, pkg, label, ok)

    # ── Tab: Ollama ───────────────────────────────────────────

    def _build_ollama_tab(self):
        tab = self._tabs.tab("Ollama")
        tab.grid_columnconfigure(0, weight=1)

        # Status row
        status_row = ctk.CTkFrame(tab, fg_color="transparent")
        status_row.grid(row=0, column=0, sticky="ew", padx=6, pady=(8,4))
        status_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(status_row, text="Backend:",
                     font=(FONTS["family"], FONTS["size_sm"]),
                     text_color=self._theme.get("text_secondary", "#aaaaaa")).grid(
                         row=0, column=0, padx=(0,8), sticky="w")
        self._ollama_status = ctk.CTkLabel(
            status_row, text="Checking…",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            text_color=self.COLOR_WARN, anchor="w")
        self._ollama_status.grid(row=0, column=1, sticky="w")

        ctk.CTkLabel(status_row, text="Latency:",
                     font=(FONTS["family"], FONTS["size_sm"]),
                     text_color=self._theme.get("text_secondary", "#aaaaaa")).grid(
                         row=1, column=0, padx=(0,8), pady=(4,0), sticky="w")
        self._ollama_latency = ctk.CTkLabel(
            status_row, text="—",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            text_color=self.COLOR_MUTED, anchor="w")
        self._ollama_latency.grid(row=1, column=1, pady=(4,0), sticky="w")

        ctk.CTkLabel(status_row, text="Active model:",
                     font=(FONTS["family"], FONTS["size_sm"]),
                     text_color=self._theme.get("text_secondary", "#aaaaaa")).grid(
                         row=2, column=0, padx=(0,8), pady=(4,0), sticky="w")
        self._ollama_model_lbl = ctk.CTkLabel(
            status_row, text=self._model,
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            text_color=self.COLOR_MUTED, anchor="w")
        self._ollama_model_lbl.grid(row=2, column=1, pady=(4,0), sticky="w")

        # Available models list
        ctk.CTkLabel(tab, text="Pulled models:",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=1, column=0, sticky="w", padx=6, pady=(10,2))

        self._models_box = ctk.CTkTextbox(
            tab, height=120, state="disabled",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            fg_color=self._theme.get("bg", "#141414"),
            text_color=self._theme.get("text_primary", "#f0f0f0"))
        self._models_box.grid(row=2, column=0, sticky="ew", padx=6, pady=(0,6))

        # Inference probe
        ctk.CTkLabel(tab, text="Inference probe  (sends: 'Reply with one word: healthy')",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=3, column=0, sticky="w", padx=6, pady=(10,2))

        probe_row = ctk.CTkFrame(tab, fg_color="transparent")
        probe_row.grid(row=4, column=0, sticky="ew", padx=6, pady=(0,4))
        probe_row.grid_columnconfigure(1, weight=1)

        self._probe_btn = ctk.CTkButton(
            probe_row, text="Run probe", width=100, height=28,
            font=(FONTS["family"], FONTS["size_sm"]),
            command=self._run_inference_probe,
            fg_color=self._theme.get("accent", "#4a9eff"),
            hover_color=self._theme.get("accent_hover", "#3a8eef"),
        )
        self._probe_btn.grid(row=0, column=0, padx=(0,10), sticky="w")

        self._probe_result = ctk.CTkLabel(
            probe_row, text="Not yet run",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            text_color=self.COLOR_MUTED, anchor="w")
        self._probe_result.grid(row=0, column=1, sticky="w")

    # ── Tab: Training Data ────────────────────────────────────

    def _build_data_tab(self):
        tab = self._tabs.tab("Training Data")
        tab.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(tab, text="JSONL Dataset Files",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=0, column=0, sticky="w", padx=6, pady=(8,2))

        self._data_frame = ctk.CTkScrollableFrame(
            tab, fg_color=self._theme.get("bg", "#141414"), corner_radius=6, height=200)
        self._data_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=(0,10))
        self._data_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(tab, text="LoRA Adapter Status",
                     font=(FONTS["family"], FONTS["size_sm"], "bold"),
                     text_color=self._theme.get("text_secondary", "#aaaaaa"),
                     anchor="w").grid(row=2, column=0, sticky="w", padx=6, pady=(4,2))

        self._adapter_label = ctk.CTkLabel(
            tab, text="Checking…",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            text_color=self.COLOR_MUTED, anchor="w")
        self._adapter_label.grid(row=3, column=0, sticky="w", padx=12, pady=(0,6))

    def _populate_data_tab(self, stats: dict):
        for w in self._data_frame.winfo_children():
            w.destroy()

        header_cols = ["File", "Records", "Size (MB)"]
        for ci, hdr in enumerate(header_cols):
            ctk.CTkLabel(self._data_frame, text=hdr,
                         font=(FONTS["family"], FONTS["size_xs"], "bold"),
                         text_color=self.COLOR_MUTED).grid(row=0, column=ci, padx=8, pady=2, sticky="w")

        if not stats["datasets"]:
            ctk.CTkLabel(self._data_frame, text="No .jsonl files found in training/data/",
                         text_color=self.COLOR_WARN,
                         font=(FONTS["family"], FONTS["size_sm"])).grid(
                             row=1, column=0, columnspan=3, padx=8, pady=4, sticky="w")
        else:
            total_records = 0
            for i, ds in enumerate(stats["datasets"], start=1):
                total_records += ds["records"]
                ctk.CTkLabel(self._data_frame, text=ds["name"],
                             font=(FONTS["family_mono"], FONTS["size_sm"]),
                             text_color=self._theme.get("text_primary", "#f0f0f0"),
                             anchor="w").grid(row=i, column=0, padx=8, pady=2, sticky="w")
                ctk.CTkLabel(self._data_frame, text=f"{ds['records']:,}",
                             font=(FONTS["family_mono"], FONTS["size_sm"]),
                             text_color=self.COLOR_OK,
                             anchor="w").grid(row=i, column=1, padx=8, pady=2, sticky="w")
                ctk.CTkLabel(self._data_frame, text=f"{ds['size_mb']} MB",
                             font=(FONTS["family_mono"], FONTS["size_sm"]),
                             text_color=self.COLOR_MUTED,
                             anchor="w").grid(row=i, column=2, padx=8, pady=2, sticky="w")

            # Total row
            ctk.CTkLabel(self._data_frame, text="TOTAL",
                         font=(FONTS["family"], FONTS["size_sm"], "bold"),
                         text_color=self.COLOR_ACCENT,
                         anchor="w").grid(row=len(stats["datasets"])+1, column=0, padx=8, pady=(6,2), sticky="w")
            ctk.CTkLabel(self._data_frame, text=f"{total_records:,}",
                         font=(FONTS["family_mono"], FONTS["size_sm"], "bold"),
                         text_color=self.COLOR_ACCENT,
                         anchor="w").grid(row=len(stats["datasets"])+1, column=1, padx=8, pady=(6,2), sticky="w")

        # Adapter
        if stats["adapter_exists"]:
            self._adapter_label.configure(
                text=f"✅  Found:  {stats['adapter_path']}", text_color=self.COLOR_OK)
        else:
            self._adapter_label.configure(
                text="⚠  No LoRA adapter found — fine-tuning has not been run yet.",
                text_color=self.COLOR_WARN)

    # ── Tab: Agent Control ────────────────────────────────────

    def _build_control_tab(self):
        tab = self._tabs.tab("Agent Control")
        tab.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            tab,
            text="Manual Loop Override",
            font=(FONTS["family"], 14, "bold"),
            text_color=self._theme.get("text_primary", "#f0f0f0"),
            anchor="w",
        ).grid(row=0, column=0, padx=10, pady=(14, 2), sticky="w")

        ctk.CTkLabel(
            tab,
            text=(
                "Emergency-stop the running ReAct loop mid-iteration.\n"
                "Useful when the agent is stuck in a tool-calling spiral\n"
                "or producing runaway inference loops."
            ),
            font=(FONTS["family"], FONTS["size_sm"]),
            text_color=self._theme.get("text_secondary", "#aaaaaa"),
            justify="left",
            anchor="w",
        ).grid(row=1, column=0, padx=10, pady=(0, 12), sticky="w")

        self._stop_var = ctk.BooleanVar(value=False)
        self._stop_toggle = ctk.CTkSwitch(
            tab,
            text="  HALT agent loop",
            font=(FONTS["family"], FONTS["size_sm"], "bold"),
            variable=self._stop_var,
            onvalue=True,
            offvalue=False,
            command=self._on_stop_toggle,
            button_color=self.COLOR_ERR,
            button_hover_color=self._c("danger_hover"),
            progress_color=self.COLOR_ERR,
        )
        self._stop_toggle.grid(row=2, column=0, padx=10, pady=(0, 8), sticky="w")

        self._stop_label = ctk.CTkLabel(
            tab, text="Loop state: idle",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            text_color=self.COLOR_MUTED, anchor="w")
        self._stop_label.grid(row=3, column=0, padx=10, sticky="w")

        # Separator
        ctk.CTkFrame(tab, height=1,
                     fg_color=self._theme.get("border", "#2a2a2a")).grid(
                         row=4, column=0, sticky="ew", padx=10, pady=14)

        # Diagnostic summary
        ctk.CTkLabel(tab, text="Last Diagnostic Summary",
                     font=(FONTS["family"], 13, "bold"),
                     text_color=self._theme.get("text_primary", "#f0f0f0"),
                     anchor="w").grid(row=5, column=0, padx=10, pady=(0, 4), sticky="w")

        self._summary_box = ctk.CTkTextbox(
            tab, height=220, state="disabled",
            font=(FONTS["family_mono"], FONTS["size_sm"]),
            fg_color=self._theme.get("bg", "#141414"),
            text_color=self._theme.get("text_primary", "#f0f0f0"))
        self._summary_box.grid(row=6, column=0, sticky="nsew", padx=10, pady=(0, 10))
        tab.grid_rowconfigure(6, weight=1)

    def _on_stop_toggle(self):
        if self._stop_var.get():
            self._stop_label.configure(
                text="⛔  Loop halt signal SENT — agent will stop after current step.",
                text_color=self.COLOR_ERR)
            if self._stop_flag is not None:
                self._stop_flag.set()
        else:
            self._stop_label.configure(
                text="Loop state: idle (halt cleared)",
                text_color=self.COLOR_OK)
            if self._stop_flag is not None:
                self._stop_flag.clear()

    def attach_stop_flag(self, event: threading.Event) -> None:
        """Called by MainWindow to wire up the real agent loop stop event."""
        self._stop_flag = event

    # ── Check runners ─────────────────────────────────────────

    def _run_all_checks(self):
        self._refresh_btn.configure(state="disabled", text="Checking…")
        t = threading.Thread(target=self._check_worker, daemon=True)
        t.start()

    def _check_worker(self):
        t0 = time.time()

        # 1 — package scan
        self.after(0, self._populate_env_tab)

        # 2 — Ollama
        ok, latency, models = _ping_ollama(self._base_url)
        self.after(0, lambda: self._update_ollama_status(ok, latency, models))

        # 3 — Training data
        stats = _get_training_data_stats()
        self.after(0, lambda s=stats: self._populate_data_tab(s))

        # 4 — Summary
        elapsed = time.time() - t0
        self.after(0, lambda: self._write_summary(ok, latency, models, stats, elapsed))
        self.after(0, lambda: self._refresh_btn.configure(state="normal", text="↺ Re-run checks"))

    def _update_ollama_status(self, ok: bool, latency: float, models: list[str]):
        if ok:
            self._ollama_status.configure(text="● Connected", text_color=self.COLOR_OK)
            self._ollama_latency.configure(text=f"{latency:.0f} ms", text_color=self.COLOR_OK)
            self._ollama_model_lbl.configure(
                text=self._model,
                text_color=self.COLOR_OK if self._model in models else self.COLOR_WARN)
        else:
            self._ollama_status.configure(text="✗ Unreachable — is Ollama running?", text_color=self.COLOR_ERR)
            self._ollama_latency.configure(text="—", text_color=self.COLOR_MUTED)
            self._ollama_model_lbl.configure(text=self._model, text_color=self.COLOR_WARN)

        self._models_box.configure(state="normal")
        self._models_box.delete("0.0", "end")
        if models:
            self._models_box.insert("end", "\n".join(f"  • {m}" for m in models))
        else:
            self._models_box.insert("end", "  (no models found — run: ollama pull llama3:8b)")
        self._models_box.configure(state="disabled")

    def _run_inference_probe(self):
        self._probe_btn.configure(state="disabled", text="Probing…")
        self._probe_result.configure(text="Sending prompt…", text_color=self.COLOR_WARN)

        def _work():
            ok_c, connected, _, _ = True, *_ping_ollama(self._base_url), None
            if not connected:
                self.after(0, lambda: (
                    self._probe_result.configure(
                        text="✗ Ollama unreachable — cannot probe", text_color=self.COLOR_ERR),
                    self._probe_btn.configure(state="normal", text="Run probe"),
                ))
                return
            ok_inf, text = _probe_inference(self._base_url, self._model)
            color  = self.COLOR_OK if ok_inf else self.COLOR_ERR
            label  = f"✅  '{text}'" if ok_inf else f"✗  {text}"
            self.after(0, lambda: (
                self._probe_result.configure(text=label, text_color=color),
                self._probe_btn.configure(state="normal", text="Run probe"),
            ))
        threading.Thread(target=_work, daemon=True).start()

    def _write_summary(self, ollama_ok, latency, models, stats, elapsed):
        ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        miss_core    = [p for p, _ in REQUIRED_PACKAGES  if not _check_package(p)]
        miss_train   = [p for p, _ in TRAINING_PACKAGES  if not _check_package(p)]
        total_records= sum(d["records"] for d in stats["datasets"])

        bottleneck = "Unknown"
        if not ollama_ok or miss_core:
            bottleneck = "Environment  (missing packages / Ollama offline)"
        elif not stats["adapter_exists"]:
            bottleneck = "Training     (LoRA adapter not yet produced)"
        else:
            bottleneck = "Data quality or Logic (check training loss)"

        breakthrough = "NO" if (not ollama_ok or not stats["adapter_exists"]) else "POSSIBLE"

        lines = [
            f"Diagnostic run: {ts}  ({elapsed:.1f}s)",
            "─" * 58,
            "",
            f"[Ollama]",
            f"  Status  : {'CONNECTED' if ollama_ok else 'OFFLINE'}",
            f"  Latency : {f'{latency:.0f} ms' if ollama_ok else 'N/A'}",
            f"  Models  : {', '.join(models) if models else 'none pulled'}",
            "",
            f"[Dependencies]",
            f"  Missing core     : {', '.join(miss_core) or 'none'}",
            f"  Missing training : {', '.join(miss_train) or 'none'}",
            "",
            f"[Training Data]",
            f"  Datasets : {len(stats['datasets'])} files, {total_records:,} total records",
            f"  Adapter  : {'found' if stats['adapter_exists'] else 'NOT FOUND'}",
            "",
            f"[Assessment]",
            f"  Breakthrough today : {breakthrough}",
            f"  Primary bottleneck : {bottleneck}",
            "",
            "─" * 58,
            "Recommended next steps:",
        ]

        if not ollama_ok:
            lines.append("  1. Start Ollama:  ollama serve")
            lines.append("  2. Pull model:    ollama pull llama3:8b")
        if miss_core:
            lines.append(f"  3. Install deps:  pip install {' '.join(miss_core)}")
        if not stats["adapter_exists"] and ollama_ok and not miss_core:
            lines.append("  4. Run fine-tuning:  python training/finetune.py")
        if not lines[-1].startswith("  "):
            lines.append("  ✅ Environment looks healthy — ready to run.")

        self._summary_box.configure(state="normal")
        self._summary_box.delete("0.0", "end")
        self._summary_box.insert("end", "\n".join(lines))
        self._summary_box.configure(state="disabled")
        self._tabs.set("Agent Control")
