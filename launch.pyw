"""
launch.pyw
──────────
LocalAgent — unified graphical launcher.
Replaces  setup.bat / run.bat / setup_training.bat.

Double-click this file to open the launcher.  No terminal needed.

 Tab 1 — Launch:          status checks  →  one-click launch
 Tab 2 — Setup:           install deps, create venv, pull Ollama model
 Tab 3 — Training Setup:  GPU check, PyTorch CUDA, LoRA deps, dataset
"""

from __future__ import annotations

import importlib, json, os, queue, subprocess, sys, threading, time
from pathlib import Path

# ── Working directory ─────────────────────────────────────────
ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# ── Bootstrap: auto-install customtkinter if missing ─────────
try:
    import customtkinter as ctk
except ImportError:
    # Use stdlib tkinter (always ships with Python) to show a
    # minimal splash while we pip-install customtkinter, then
    # restart this script so the fresh import works cleanly.
    import tkinter as tk
    from tkinter import ttk

    _root = tk.Tk()
    _root.title("LocalAgent")
    _root.geometry("420x150")
    _root.configure(bg="#0d0d0d")
    _root.resizable(False, False)
    _root.update_idletasks()
    _root.geometry(
        f"420x150"
        f"+{(_root.winfo_screenwidth()  - 420) // 2}"
        f"+{(_root.winfo_screenheight() - 150) // 2}"
    )

    tk.Label(_root, text="LocalAgent — First-Run Setup",
             bg="#0d0d0d", fg="#f0f0f0",
             font=("Segoe UI", 13, "bold")).pack(pady=(20, 4))

    _msg = tk.Label(_root, text="Installing launcher UI (customtkinter)…",
                    bg="#0d0d0d", fg="#888888", font=("Consolas", 10))
    _msg.pack()

    _bar = ttk.Progressbar(_root, mode="indeterminate", length=340)
    _bar.pack(pady=10)
    _bar.start(10)

    def _do_bootstrap():
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "customtkinter", "-q"],
                **({"creationflags": subprocess.CREATE_NO_WINDOW}
                   if os.name == "nt" else {}),
            )
            _bar.stop()
            _msg.config(text="Done — starting launcher…", fg="#4caf50")
            _root.update()
            _root.after(700, _relaunch)
        except Exception as _e:
            _bar.stop()
            _msg.config(text=f"Install failed: {_e}", fg="#f44336")
            tk.Label(_root,
                     text="Try:  pip install customtkinter  in a terminal.",
                     bg="#0d0d0d", fg="#888888",
                     font=("Segoe UI", 10)).pack()

    def _relaunch():
        _root.destroy()
        # Replace this process with a fresh one so the new import works
        os.execv(sys.executable, [sys.executable] + sys.argv)

    _root.after(150, _do_bootstrap)
    _root.mainloop()
    sys.exit(0)

# ── Theme ─────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG        = "#0d0d0d"
SURFACE   = "#161616"
SURFACE2  = "#1e1e1e"
ACCENT    = "#4a9eff"
SUCCESS   = "#4caf50"
WARNING   = "#ff9800"
DANGER    = "#f44336"
TEXT      = "#f0f0f0"
MUTED     = "#555555"
FONT      = "Segoe UI"
MONO      = "Consolas"

POPULAR_MODELS = [
    "qwen2.5:14b   (14B · ~9 GB VRAM — recommended)",
    "qwen2.5:7b    (7B  · ~5 GB VRAM — lighter)",
    "llama3.1:8b   (8B  · ~5 GB VRAM)",
    "mistral:7b    (7B  · ~5 GB VRAM — great for coding)",
    "deepseek-r1:8b(8B  · ~5 GB VRAM — strong reasoning)",
    "codellama:7b  (7B  · ~5 GB VRAM — coding-focused)",
    "Skip — I'll pull a model manually",
]

MODEL_TAGS = {
    "qwen2.5:14b":     "qwen2.5:14b",
    "qwen2.5:7b":      "qwen2.5:7b",
    "llama3.1:8b":     "llama3.1:8b",
    "mistral:7b":      "mistral:7b",
    "deepseek-r1:8b":  "deepseek-r1:8b",
    "codellama:7b":    "codellama:7b",
    "Skip":            None,
}


# ── Helpers ───────────────────────────────────────────────────

def _venv_python() -> Path:
    if os.name == "nt":
        for cand in [ROOT / ".venv/Scripts/pythonw.exe",
                     ROOT / ".venv/Scripts/python.exe"]:
            if cand.exists():
                return cand
    else:
        for cand in [ROOT / ".venv/bin/python3",
                     ROOT / ".venv/bin/python"]:
            if cand.exists():
                return cand
    return Path(sys.executable)


def _venv_ok() -> bool:
    if os.name == "nt":
        return (ROOT / ".venv/Scripts/python.exe").exists()
    return (ROOT / ".venv/bin/python").exists()


def _ollama_installed() -> bool:
    try:
        r = subprocess.run(["ollama", "--version"],
                           capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _ollama_running() -> bool:
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
        return True
    except Exception:
        return False


def _start_ollama() -> None:
    try:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        subprocess.Popen(["ollama", "serve"],
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, **kw)
    except Exception:
        pass


def _get_models() -> list[str]:
    try:
        import urllib.request
        with urllib.request.urlopen(
            "http://localhost:11434/api/tags", timeout=5
        ) as resp:
            data = json.loads(resp.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _model_tag_from_choice(choice: str) -> str | None:
    key = choice.split()[0]
    return MODEL_TAGS.get(key)


# ── Reusable widgets ──────────────────────────────────────────

class CheckRow(ctk.CTkFrame):
    """Status row: dot + label + badge."""

    def __init__(self, parent, label: str, **kw):
        super().__init__(parent, fg_color="transparent", **kw)
        self.grid_columnconfigure(1, weight=1)
        self._dot = ctk.CTkLabel(self, text="○", width=22,
                                  font=(FONT, 13), text_color=MUTED)
        self._dot.grid(row=0, column=0, padx=(0, 8))
        self._lbl = ctk.CTkLabel(self, text=label, font=(FONT, 12),
                                  anchor="w", text_color=MUTED)
        self._lbl.grid(row=0, column=1, sticky="w")
        self._badge = ctk.CTkLabel(self, text="",
                                    font=(MONO, 10), text_color=MUTED)
        self._badge.grid(row=0, column=2, padx=(8, 0))

    def _set(self, dot, dot_color, lbl_color, badge=""):
        self._dot.configure(text=dot, text_color=dot_color)
        self._lbl.configure(text_color=lbl_color)
        if badge:
            self._badge.configure(text=badge, text_color=dot_color)

    def set_pending(self):   self._set("◌", MUTED, MUTED)
    def set_checking(self):  self._set("◎", ACCENT, TEXT)
    def set_ok(self, b=""):  self._set("●", SUCCESS, TEXT, b)
    def set_warn(self, b=""): self._set("●", WARNING, WARNING, b)
    def set_fail(self, b=""): self._set("✗", DANGER, DANGER, b)


class LogBox(ctk.CTkTextbox):
    """Scrollable, auto-scrolling log output box."""

    def __init__(self, parent, **kw):
        kw.setdefault("state", "disabled")
        kw.setdefault("font", (MONO, 11))
        kw.setdefault("fg_color", "#0a0a0a")
        kw.setdefault("text_color", "#cccccc")
        kw.setdefault("wrap", "word")
        super().__init__(parent, **kw)
        self._colors = {
            "ok":   SUCCESS,
            "warn": WARNING,
            "err":  DANGER,
            "info": ACCENT,
            "dim":  MUTED,
        }

    def append(self, text: str, tag: str = "") -> None:
        """Thread-safe append. tag = 'ok'|'warn'|'err'|'info'|'dim'|''"""
        def _do():
            self.configure(state="normal")
            # Insert colored text using tags
            self.insert("end", text + "\n")
            self.see("end")
            self.configure(state="disabled")
        self.after(0, _do)

    def clear(self) -> None:
        def _do():
            self.configure(state="normal")
            self.delete("0.0", "end")
            self.configure(state="disabled")
        self.after(0, _do)


# ── Main window ───────────────────────────────────────────────

class LauncherApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("LocalAgent")
        self.resizable(False, True)   # allow vertical resize so nothing gets cut off
        self.minsize(500, 640)
        self.configure(fg_color=BG)
        self._center(500, 720)

        self._busy = False           # prevent double-clicks on action buttons
        self._setup_thread = None
        self._train_thread  = None

        self._build_skeleton()
        self.after(300, self._startup)

    # ── Layout skeleton ───────────────────────────────────────

    def _build_skeleton(self):
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ── Header ────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, pady=(28, 0))

        ctk.CTkLabel(hdr, text="⬡", font=(FONT, 46), text_color=ACCENT).pack()
        ctk.CTkLabel(hdr, text="LocalAgent",
                     font=(FONT, 24, "bold"), text_color=TEXT).pack()
        ctk.CTkLabel(hdr, text="Your private, 100 % local AI agent",
                     font=(FONT, 11), text_color=MUTED).pack(pady=(2, 0))

        # ── Tab strip ─────────────────────────────────────────
        self._tabs = ctk.CTkSegmentedButton(
            self,
            values=["Launch", "Setup", "Training"],
            font=(FONT, 12, "bold"),
            fg_color=SURFACE,
            selected_color=ACCENT,
            selected_hover_color="#3a8eef",
            unselected_color=SURFACE,
            unselected_hover_color=SURFACE2,
            command=self._on_tab,
        )
        self._tabs.grid(row=1, column=0, padx=32, pady=(20, 0), sticky="ew")
        self._tabs.set("Launch")

        # ── Page container ────────────────────────────────────
        self._pages: dict[str, ctk.CTkFrame] = {}
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.grid(row=2, column=0, sticky="nsew", padx=0, pady=0)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        self._container = container

        self._build_launch_page()
        self._build_setup_page()
        self._build_training_page()

    # ── Tab switching ─────────────────────────────────────────

    def _on_tab(self, value: str):
        for name, frame in self._pages.items():
            if name == value:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_remove()

    def _show_tab(self, name: str):
        self._tabs.set(name)
        self._on_tab(name)

    # ── Startup logic ─────────────────────────────────────────

    def _startup(self):
        if _venv_ok():
            self._show_tab("Launch")
            threading.Thread(target=self._run_launch_checks, daemon=True).start()
        else:
            self._show_tab("Setup")
            self._set_setup_status(
                "Virtual environment not found — run Setup to get started.", WARNING
            )

    # ══════════════════════════════════════════════════════════
    # TAB 1 — LAUNCH
    # ══════════════════════════════════════════════════════════

    def _build_launch_page(self):
        page = ctk.CTkFrame(self._container, fg_color="transparent")
        self._pages["Launch"] = page
        page.grid_columnconfigure(0, weight=1)

        # Check rows
        checks_frame = ctk.CTkFrame(page, fg_color=SURFACE, corner_radius=12)
        checks_frame.pack(fill="x", padx=32, pady=(18, 0))
        self._chk = {
            "python": CheckRow(checks_frame, "Python 3.10+"),
            "venv":   CheckRow(checks_frame, "Virtual environment  (.venv)"),
            "ollama": CheckRow(checks_frame, "Ollama service"),
            "model":  CheckRow(checks_frame, "AI model loaded"),
        }
        for i, row in enumerate(self._chk.values()):
            pad_top = 14 if i == 0 else 6
            pad_bot = 14 if i == len(self._chk) - 1 else 6
            row.pack(fill="x", padx=16, pady=(pad_top, pad_bot))

        # Status
        self._launch_status = ctk.CTkLabel(
            page, text="Checking your setup…",
            font=(FONT, 11), text_color=MUTED)
        self._launch_status.pack(pady=(16, 0))

        # Progress bar
        self._launch_bar = ctk.CTkProgressBar(
            page, fg_color=SURFACE2, progress_color=ACCENT,
            height=4, corner_radius=2, width=360)
        self._launch_bar.set(0)
        self._launch_bar.pack(pady=(8, 0))

        # Launch button
        self._launch_btn = ctk.CTkButton(
            page, text="Launch  →", height=46, width=210,
            font=(FONT, 15, "bold"),
            fg_color="#1a3a1a", hover_color="#1a3a1a",
            text_color="#3a6a3a", corner_radius=23,
            state="disabled", command=self._do_launch,
        )
        self._launch_btn.pack(pady=(20, 0))

        # Repair link
        self._repair_btn = ctk.CTkButton(
            page, text="",
            height=28, fg_color="transparent",
            hover_color=SURFACE2, text_color=MUTED,
            font=(FONT, 11), command=self._goto_setup,
        )
        self._repair_btn.pack(pady=(6, 20))

    # ── Launch checks ──────────────────────────────────────────

    def _set_launch_status(self, text: str, progress: float,
                            color: str = MUTED):
        def _do():
            self._launch_status.configure(text=text, text_color=color)
            self._launch_bar.set(progress)
        self.after(0, _do)

    def _run_launch_checks(self):
        ok = {}

        # Python
        self._set_launch_status("Checking Python…", 0.1)
        self._chk["python"].set_checking()
        time.sleep(0.25)
        py_ok = sys.version_info >= (3, 10)
        vi = sys.version_info
        if py_ok:
            self._chk["python"].set_ok(f"v{vi.major}.{vi.minor}.{vi.micro}")
        else:
            self._chk["python"].set_fail("v3.10+ required")
        ok["python"] = py_ok

        # Venv
        self._set_launch_status("Checking virtual environment…", 0.3)
        self._chk["venv"].set_checking()
        time.sleep(0.2)
        v_ok = _venv_ok()
        if v_ok:
            self._chk["venv"].set_ok(".venv found")
        else:
            self._chk["venv"].set_fail("Not found — run Setup tab")
        ok["venv"] = v_ok

        # Ollama
        self._set_launch_status("Checking Ollama…", 0.5)
        self._chk["ollama"].set_checking()
        time.sleep(0.2)
        if not _ollama_installed():
            self._chk["ollama"].set_fail("Not installed")
            ok["ollama"] = False
        else:
            if not _ollama_running():
                self._set_launch_status("Starting Ollama…", 0.55)
                _start_ollama()
                for _ in range(15):
                    time.sleep(1)
                    if _ollama_running():
                        break
            if _ollama_running():
                self._chk["ollama"].set_ok("Running on :11434")
                ok["ollama"] = True
            else:
                self._chk["ollama"].set_warn("Offline — run: ollama serve")
                ok["ollama"] = False

        # Model
        self._set_launch_status("Checking AI model…", 0.75)
        self._chk["model"].set_checking()
        time.sleep(0.25)
        models = _get_models()
        if models:
            best = sorted(models,
                          key=lambda m: any(s in m for s in ("14b","13b","12b")),
                          reverse=True)[0]
            self._chk["model"].set_ok(best)
            ok["model"] = True
        else:
            self._chk["model"].set_warn("No models — use Setup tab to pull one")
            ok["model"] = False

        # Result
        self._set_launch_status("", 1.0)
        if ok.get("python") and ok.get("venv"):
            self.after(0, self._enable_launch_btn, ok)
        else:
            self.after(0, lambda: self._repair_btn.configure(
                text="Open Setup to fix these issues →"))
            self._set_launch_status(
                "Setup incomplete — open the Setup tab", WARNING, WARNING)

    def _enable_launch_btn(self, ok: dict):
        warnings = []
        if not ok.get("ollama"):
            warnings.append("Ollama offline")
        if not ok.get("model"):
            warnings.append("no model pulled")
        if warnings:
            self._launch_status.configure(
                text="⚠  Note: " + " · ".join(warnings) + " (fix in Setup tab)",
                text_color=WARNING)
        else:
            self._launch_status.configure(
                text="Everything looks good — ready to launch!",
                text_color=SUCCESS)

        self._launch_btn.configure(
            state="normal",
            fg_color=SUCCESS, hover_color="#388e3c", text_color="white",
        )
        self._launch_btn.focus_set()

    def _do_launch(self):
        if self._busy:
            return
        self._busy = True
        self._launch_btn.configure(state="disabled", text="Launching…",
                                    fg_color="#1a3a1a", text_color="#7ec89e")
        self._launch_bar.configure(mode="indeterminate")
        self._launch_bar.start()

        def _go():
            py = _venv_python()
            try:
                kw = {"creationflags": subprocess.CREATE_NO_WINDOW} \
                     if os.name == "nt" else {}
                proc = subprocess.Popen([str(py), "main.py"], **kw)
                # Wait a moment then check the process is still alive
                time.sleep(3.0)
                if proc.poll() is None:
                    # Still running — safe to close the launcher
                    self.after(0, self.destroy)
                else:
                    # main.py exited immediately — show error, stay open
                    code = proc.returncode
                    self._busy = False
                    self.after(0, lambda: (
                        self._launch_status.configure(
                            text=f"main.py exited (code {code}) — check the Setup tab or logs",
                            text_color=DANGER),
                        self._launch_bar.stop(),
                        self._launch_btn.configure(
                            state="normal", text="Launch  →",
                            fg_color=SUCCESS, text_color="white"),
                    ))
            except Exception as exc:
                self._busy = False
                self.after(0, lambda: (
                    self._launch_status.configure(
                        text=f"Launch failed: {exc}", text_color=DANGER),
                    self._launch_bar.stop(),
                    self._launch_btn.configure(
                        state="normal", text="Launch  →",
                        fg_color=SUCCESS, text_color="white"),
                ))

        threading.Thread(target=_go, daemon=True).start()

    def _goto_setup(self):
        self._show_tab("Setup")

    # ══════════════════════════════════════════════════════════
    # TAB 2 — SETUP
    # ══════════════════════════════════════════════════════════

    def _build_setup_page(self):
        page = ctk.CTkFrame(self._container, fg_color="transparent")
        self._pages["Setup"] = page
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        # ── Model selector ────────────────────────────────────
        sel_frame = ctk.CTkFrame(page, fg_color=SURFACE, corner_radius=10)
        sel_frame.pack(fill="x", padx=28, pady=(16, 0))
        sel_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(sel_frame, text="AI Model:",
                     font=(FONT, 12), text_color=TEXT).grid(
            row=0, column=0, padx=(14, 8), pady=12, sticky="w")

        self._model_var = ctk.StringVar(
            value="qwen2.5:14b   (14B · ~9 GB VRAM — recommended)")
        self._model_menu = ctk.CTkOptionMenu(
            sel_frame, variable=self._model_var,
            values=POPULAR_MODELS,
            fg_color=SURFACE2, button_color=ACCENT,
            button_hover_color="#3a8eef",
            font=(MONO, 11), dropdown_font=(MONO, 11),
            width=340,
        )
        self._model_menu.grid(row=0, column=1, padx=(0, 14), pady=10, sticky="ew")

        # ── Step indicator ────────────────────────────────────
        step_frame = ctk.CTkFrame(page, fg_color="transparent")
        step_frame.pack(fill="x", padx=28, pady=(10, 0))
        self._step_labels: list[ctk.CTkLabel] = []
        steps = ["Python", "Ollama", "Venv", "Packages", "Folders", "Model"]
        for i, s in enumerate(steps):
            lbl = ctk.CTkLabel(step_frame, text=f"{i+1}. {s}",
                               font=(FONT, 10), text_color=MUTED,
                               width=70)
            lbl.pack(side="left", padx=2)
            self._step_labels.append(lbl)

        # ── Log box ───────────────────────────────────────────
        self._setup_log_box = LogBox(page, height=260)
        self._setup_log_box.pack(fill="x", expand=False,
                                  padx=28, pady=(8, 0))
        self._setup_log_box.append(
            "Ready — choose a model above then click Start Setup.", "dim")

        # ── Progress bar ──────────────────────────────────────
        self._setup_bar = ctk.CTkProgressBar(
            page, fg_color=SURFACE2, progress_color=ACCENT,
            height=4, corner_radius=2)
        self._setup_bar.set(0)
        self._setup_bar.pack(fill="x", padx=28, pady=(6, 0))

        # ── Status label ──────────────────────────────────────
        self._setup_status_lbl = ctk.CTkLabel(
            page, text="", font=(FONT, 11), text_color=MUTED)
        self._setup_status_lbl.pack(pady=(4, 0))

        # ── Buttons ───────────────────────────────────────────
        btn_row = ctk.CTkFrame(page, fg_color="transparent")
        btn_row.pack(pady=(8, 16))

        self._setup_btn = ctk.CTkButton(
            btn_row, text="▶  Start Setup", width=160, height=40,
            font=(FONT, 13, "bold"),
            fg_color=ACCENT, hover_color="#3a8eef",
            command=self._start_setup,
        )
        self._setup_btn.pack(side="left", padx=6)

        self._setup_launch_btn = ctk.CTkButton(
            btn_row, text="Launch  →", width=130, height=40,
            font=(FONT, 13, "bold"),
            fg_color="#1a3a1a", hover_color="#1a3a1a",
            text_color="#3a6a3a", state="disabled",
            command=self._do_launch,
        )
        self._setup_launch_btn.pack(side="left", padx=6)

    # ── Setup helpers ─────────────────────────────────────────

    def _log(self, text: str, tag: str = ""):
        self._setup_log_box.append(text, tag)

    def _set_setup_status(self, text: str, color: str = MUTED):
        def _do():
            self._setup_status_lbl.configure(text=text, text_color=color)
        self.after(0, _do)

    def _set_setup_bar(self, value: float):
        self.after(0, lambda: self._setup_bar.set(value))

    def _highlight_step(self, index: int):
        def _do():
            for i, lbl in enumerate(self._step_labels):
                if i < index:
                    lbl.configure(text_color=SUCCESS)
                elif i == index:
                    lbl.configure(text_color=ACCENT)
                else:
                    lbl.configure(text_color=MUTED)
        self.after(0, _do)

    def _run_logged(self, cmd: list, env=None, cwd=None) -> int:
        """Run a command and stream its output to the log box. Returns exit code."""
        kw: dict = dict(
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True, bufsize=1,
            cwd=str(cwd or ROOT),
        )
        if os.name == "nt":
            kw["creationflags"] = (subprocess.CREATE_NO_WINDOW |
                                   subprocess.CREATE_NEW_PROCESS_GROUP)
        if env:
            kw["env"] = env

        try:
            proc = subprocess.Popen(cmd, **kw)
            for line in proc.stdout:
                stripped = line.rstrip()
                if stripped:
                    self._log(stripped)
            proc.wait()
            return proc.returncode
        except FileNotFoundError:
            self._log(f"  [ERROR] Command not found: {cmd[0]}", "err")
            return 1
        except Exception as exc:
            self._log(f"  [ERROR] {exc}", "err")
            return 1

    def _start_setup(self):
        if self._busy:
            return
        self._busy = True
        self._setup_btn.configure(state="disabled", text="Setting up…")
        self._setup_log_box.clear()
        self._set_setup_status("Setup running — this may take a few minutes…", ACCENT)
        model_choice = self._model_var.get()
        model_tag = _model_tag_from_choice(model_choice)
        self._setup_thread = threading.Thread(
            target=self._run_setup, args=(model_tag,), daemon=True)
        self._setup_thread.start()

    def _run_setup(self, model_tag: str | None):
        """Full setup flow — runs in background thread."""
        n_steps = 6

        # ── Step 1: Python ────────────────────────────────────
        self._highlight_step(0)
        self._set_setup_bar(1 / n_steps * 0.5)
        self._set_setup_status("Step 1 / 6 — Checking Python…", ACCENT)
        self._log("\n── Step 1/6: Python ─────────────────────────────────", "info")
        vi = sys.version_info
        if vi >= (3, 10):
            self._log(f"  ✅ Python {vi.major}.{vi.minor}.{vi.micro} — OK", "ok")
        else:
            self._log(f"  ✗  Python {vi.major}.{vi.minor} found — need 3.10+", "err")
            self._log("     Download: https://www.python.org/downloads/", "warn")
            self._setup_failed("Python 3.10+ is required.")
            return

        # ── Step 2: Ollama ────────────────────────────────────
        self._highlight_step(1)
        self._set_setup_bar(2 / n_steps * 0.5)
        self._set_setup_status("Step 2 / 6 — Checking Ollama…", ACCENT)
        self._log("\n── Step 2/6: Ollama ─────────────────────────────────", "info")
        if _ollama_installed():
            self._log("  ✅ Ollama is installed.", "ok")
        else:
            self._log("  ✗  Ollama not found.", "err")
            self._log("  Opening Ollama download page in your browser…", "warn")
            self._log("  After installing Ollama, click Start Setup again.", "warn")
            import webbrowser
            webbrowser.open("https://ollama.ai/download")
            self._setup_failed(
                "Ollama not found. Install it, then click Start Setup again.")
            return

        if not _ollama_running():
            self._log("  Starting Ollama service…", "dim")
            _start_ollama()
            for _ in range(15):
                time.sleep(1)
                if _ollama_running():
                    break
        if _ollama_running():
            self._log("  ✅ Ollama is running on :11434", "ok")
        else:
            self._log("  ⚠  Ollama did not start. Try: ollama serve", "warn")

        # ── Step 3: Virtual environment ───────────────────────
        self._highlight_step(2)
        self._set_setup_bar(3 / n_steps * 0.5)
        self._set_setup_status("Step 3 / 6 — Creating virtual environment…", ACCENT)
        self._log("\n── Step 3/6: Virtual environment ────────────────────", "info")
        if _venv_ok():
            self._log("  ✅ .venv already exists — skipping.", "ok")
        else:
            self._log("  Creating .venv…", "dim")
            rc = self._run_logged([sys.executable, "-m", "venv", ".venv"])
            if rc != 0 or not _venv_ok():
                self._setup_failed("Failed to create virtual environment.")
                return
            self._log("  ✅ .venv created.", "ok")

        # ── Step 4: Install packages ──────────────────────────
        self._highlight_step(3)
        self._set_setup_bar(4 / n_steps * 0.5)
        self._set_setup_status("Step 4 / 6 — Installing packages (5-10 min)…", ACCENT)
        self._log("\n── Step 4/6: Installing packages ────────────────────", "info")
        self._log("  This may take 5-10 minutes on the first run…", "dim")

        # Use the venv pip
        venv_pip = _venv_python().parent / "pip.exe" \
            if os.name == "nt" else _venv_python().parent / "pip"
        pip_cmd = [str(venv_pip)] if venv_pip.exists() \
            else [str(_venv_python()), "-m", "pip"]

        # Upgrade pip silently
        self._run_logged(pip_cmd + ["install", "--upgrade", "pip", "-q"])

        # Install requirements
        rc = self._run_logged(
            pip_cmd + ["install", "-r", "requirements.txt", "--no-warn-script-location"])
        if rc != 0:
            self._log("  ⚠  Some packages may have failed — continuing anyway.", "warn")
        else:
            self._log("  ✅ All packages installed.", "ok")

        # ── Step 5: Create directories ────────────────────────
        self._highlight_step(4)
        self._set_setup_bar(5 / n_steps * 0.5)
        self._set_setup_status("Step 5 / 6 — Creating data folders…", ACCENT)
        self._log("\n── Step 5/6: Creating data directories ──────────────", "info")
        for d in [
            ROOT / "data/chroma_db",
            ROOT / "data/sessions",
            ROOT / "data/logs",
            ROOT / "data/uploads",
            ROOT / "training/data",
            ROOT / "training/output",
        ]:
            d.mkdir(parents=True, exist_ok=True)
        self._log("  ✅ Directories ready.", "ok")

        # ── Step 6: Pull model ────────────────────────────────
        self._highlight_step(5)
        self._set_setup_bar(0.9)
        self._set_setup_status("Step 6 / 6 — Pulling AI model…", ACCENT)
        self._log("\n── Step 6/6: AI model ───────────────────────────────", "info")
        if model_tag is None:
            self._log("  Skipped — pull a model later: ollama pull <model>", "dim")
        else:
            existing = _get_models()
            if any(model_tag in m for m in existing):
                self._log(f"  ✅ {model_tag} is already pulled.", "ok")
            else:
                self._log(f"  Pulling {model_tag}  (may take 10-30 min)…", "dim")
                self._log("  Progress will appear below:", "dim")
                rc = self._run_logged(["ollama", "pull", model_tag])
                if rc == 0:
                    self._log(f"  ✅ {model_tag} downloaded.", "ok")
                    # Update config
                    self._update_config_model(model_tag)
                else:
                    self._log(f"  ⚠  Pull failed. Run manually: ollama pull {model_tag}", "warn")

        # ── Done! ─────────────────────────────────────────────
        self._set_setup_bar(1.0)
        self._highlight_step(6)
        self._log("\n" + "═" * 52, "ok")
        self._log("  Setup complete!  Click Launch → to start LocalAgent.", "ok")
        self._log("═" * 52 + "\n", "ok")
        self._set_setup_status("Setup complete!", SUCCESS)

        self._busy = False
        self.after(0, lambda: (
            self._setup_btn.configure(state="normal", text="▶  Re-run Setup"),
            self._setup_launch_btn.configure(
                state="normal",
                fg_color=SUCCESS, hover_color="#388e3c", text_color="white"),
        ))
        # Refresh the launch tab in the background
        threading.Thread(target=self._run_launch_checks, daemon=True).start()

    def _setup_failed(self, reason: str):
        self._log(f"\n  ✗  Setup stopped: {reason}", "err")
        self._set_setup_status(f"Setup failed: {reason}", DANGER)
        self._busy = False
        self.after(0, lambda: self._setup_btn.configure(
            state="normal", text="▶  Retry Setup"))

    def _update_config_model(self, model_tag: str):
        """Write selected model name into config/config.yaml."""
        try:
            import re
            cfg_path = ROOT / "config" / "config.yaml"
            if not cfg_path.exists():
                return
            with open(cfg_path, encoding="utf-8") as f:
                content = f.read()
            content = re.sub(r'(^\s*model:\s*")[^"]*(")',
                             rf'\g<1>{model_tag}\g<2>',
                             content, count=1, flags=re.MULTILINE)
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write(content)
            self._log(f"  Config updated: model = {model_tag}", "dim")
        except Exception as e:
            self._log(f"  ⚠  Could not update config: {e}", "warn")

    # ══════════════════════════════════════════════════════════
    # TAB 3 — TRAINING SETUP
    # ══════════════════════════════════════════════════════════

    def _build_training_page(self):
        page = ctk.CTkFrame(self._container, fg_color="transparent")
        self._pages["Training"] = page
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        # Info card
        info = ctk.CTkFrame(page, fg_color=SURFACE, corner_radius=10)
        info.pack(fill="x", padx=28, pady=(16, 0))

        ctk.CTkLabel(info,
                     text="LoRA / QLoRA Fine-Tuning Setup",
                     font=(FONT, 13, "bold"), text_color=TEXT,
                     anchor="w").pack(anchor="w", padx=14, pady=(12, 2))
        self._train_info_lbl = ctk.CTkLabel(info,
                     text=(
                         "Installs PyTorch (CUDA), Unsloth, HuggingFace TRL, and PEFT\n"
                         "into a separate .venv_train environment.  Requires:\n"
                         "  • NVIDIA GPU with 8 GB+ VRAM     • CUDA 12.1+\n"
                         "  • ~20 GB free disk space"
                     ),
                     font=(FONT, 11), text_color=MUTED,
                     justify="left", anchor="w")
        self._train_info_lbl.pack(anchor="w", padx=14, pady=(0, 12))

        # Dataset option
        ds_row = ctk.CTkFrame(page, fg_color="transparent")
        ds_row.pack(fill="x", padx=28, pady=(8, 0))
        ctk.CTkLabel(ds_row, text="Starter dataset:",
                     font=(FONT, 12), text_color=TEXT).pack(side="left", padx=(0, 8))
        self._dataset_var = ctk.StringVar(value="Alpaca 52K (general instruction)")
        ctk.CTkOptionMenu(
            ds_row,
            variable=self._dataset_var,
            values=[
                "Alpaca 52K (general instruction)",
                "Code-Alpaca 20K (coding)",
                "Skip — I'll add my own data",
            ],
            fg_color=SURFACE2, button_color=ACCENT,
            button_hover_color="#3a8eef",
            font=(MONO, 11), dropdown_font=(MONO, 11),
            width=260,
        ).pack(side="left")

        # Log box
        self._train_log_box = LogBox(page, height=220)
        self._train_log_box.pack(fill="x", expand=False, padx=28, pady=(10, 0))
        self._train_log_box.append(
            "Independent of the main agent — no need to run Setup or Launch first.\n"
            "Click 'Start Training Setup' to install PyTorch + LoRA deps.", "dim")

        # Progress
        self._train_bar = ctk.CTkProgressBar(
            page, fg_color=SURFACE2, progress_color=WARNING,
            height=4, corner_radius=2)
        self._train_bar.set(0)
        self._train_bar.pack(fill="x", padx=28, pady=(6, 0))

        self._train_status_lbl = ctk.CTkLabel(
            page, text="", font=(FONT, 11), text_color=MUTED)
        self._train_status_lbl.pack(pady=(4, 0))

        # Buttons — stacked full-width so text is always readable
        self._train_btn = ctk.CTkButton(
            page, text="▶  Start Training Setup",
            height=46, font=(FONT, 14, "bold"),
            fg_color=WARNING, hover_color="#e68900", text_color="#0d0d0d",
            command=self._start_training_setup,
        )
        self._train_btn.pack(fill="x", padx=28, pady=(10, 4))

        self._finetune_btn = ctk.CTkButton(
            page, text="▶  Run fine-tuning  →",
            height=42, font=(FONT, 13, "bold"),
            fg_color=ACCENT, hover_color="#3a8eef", text_color="white",
            command=self._run_finetune,
        )
        self._finetune_btn.pack(fill="x", padx=28, pady=(0, 16))

    # ── Training setup helpers ────────────────────────────────

    def _tlog(self, text: str, tag: str = ""):
        self._train_log_box.append(text, tag)

    def _set_train_status(self, text: str, color: str = MUTED):
        def _do():
            self._train_status_lbl.configure(text=text, text_color=color)
        self.after(0, _do)

    def _set_train_bar(self, value: float):
        self.after(0, lambda: self._train_bar.set(value))

    def _run_logged_train(self, cmd: list, env=None, cwd=None) -> int:
        """Like _run_logged but outputs to train log box."""
        kw: dict = dict(
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True, bufsize=1, cwd=str(cwd or ROOT),
        )
        if os.name == "nt":
            kw["creationflags"] = (subprocess.CREATE_NO_WINDOW |
                                   subprocess.CREATE_NEW_PROCESS_GROUP)
        if env:
            kw["env"] = env
        try:
            proc = subprocess.Popen(cmd, **kw)
            for line in proc.stdout:
                stripped = line.rstrip()
                if stripped:
                    self._tlog(stripped)
            proc.wait()
            return proc.returncode
        except FileNotFoundError:
            self._tlog(f"  [ERROR] Command not found: {cmd[0]}", "err")
            return 1
        except Exception as exc:
            self._tlog(f"  [ERROR] {exc}", "err")
            return 1

    def _start_training_setup(self):
        if self._busy:
            return
        self._busy = True
        self._train_btn.configure(state="disabled", text="Setting up…")
        self._train_log_box.clear()
        ds_choice = self._dataset_var.get()
        self._train_thread = threading.Thread(
            target=self._run_training_setup, args=(ds_choice,), daemon=True)
        self._train_thread.start()

    def _run_training_setup(self, ds_choice: str):
        n = 4

        # ── Step 1: GPU check ────────────────────────────────
        self._set_train_bar(0.1)
        self._tlog("\n── Step 1/4: GPU / CUDA check ───────────────────────", "info")
        gpu_name = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
                stdin=subprocess.DEVNULL)
            if result.returncode == 0:
                gpu_info = result.stdout.strip().splitlines()[0]
                gpu_name = gpu_info
                self._tlog(f"  ✅ GPU detected: {gpu_info}", "ok")
                # Update the info card with real GPU details
                name_part, vram_part = (gpu_info.split(",") + [""])[:2]
                vram_str = vram_part.strip() if vram_part.strip() else "?"
                self.after(0, lambda n=name_part.strip(), v=vram_str: (
                    self._train_info_lbl.configure(
                        text=(
                            "Installs PyTorch (CUDA), Unsloth, HuggingFace TRL, and PEFT\n"
                            "into a separate .venv_train environment.\n"
                            f"  • GPU: {n}  ({v})\n"
                            "  • ~20 GB free disk space required"
                        )
                    )
                ))
            else:
                self._tlog("  ⚠  nvidia-smi returned an error — GPU may not be available.", "warn")
        except FileNotFoundError:
            self._tlog("  ⚠  nvidia-smi not found — training will run on CPU (slow).", "warn")

        # Check CUDA Toolkit (nvcc) — different from the GPU driver!
        self._tlog("", "")
        self._tlog("  Checking CUDA Toolkit (nvcc)…", "dim")
        nvcc_found = False
        try:
            nvcc_result = subprocess.run(
                ["nvcc", "--version"],
                capture_output=True, text=True, timeout=10,
                stdin=subprocess.DEVNULL)
            if nvcc_result.returncode == 0:
                nvcc_found = True
                for line in nvcc_result.stdout.splitlines():
                    if "release" in line.lower():
                        self._tlog(f"  ✅ CUDA Toolkit detected: {line.strip()}", "ok")
                        break
                else:
                    self._tlog("  ✅ CUDA Toolkit (nvcc) is installed.", "ok")
            else:
                self._tlog("  ⚠  nvcc returned an error — CUDA Toolkit may be incomplete.", "warn")
        except FileNotFoundError:
            self._tlog("  ⚠  CUDA Toolkit NOT found  (nvcc not in PATH).", "warn")
            self._tlog("     Your GPU driver is installed — but that's not the same as", "warn")
            self._tlog("     the CUDA Toolkit, which PyTorch/Unsloth also needs.", "warn")
            self._tlog("", "")
            self._tlog("  ► Install CUDA Toolkit 12.1 (matches PyTorch index used here):", "warn")
            self._tlog("    https://developer.nvidia.com/cuda-12-1-0-download-archive", "warn")
            self._tlog("  ► After installing: RESTART your PC, then re-run Training Setup.", "warn")
            self._tlog("", "")
            self._tlog("  Continuing setup — PyTorch will be installed but GPU may not", "warn")
            self._tlog("  be usable until CUDA Toolkit is present and the PC is restarted.", "warn")

        # ── Step 2: Training venv ────────────────────────────
        self._set_train_bar(0.25)
        self._tlog("\n── Step 2/4: Training virtual environment ───────────", "info")
        venv_train = ROOT / ".venv_train"
        if (venv_train / "Scripts" / "python.exe").exists() or \
           (venv_train / "bin" / "python").exists():
            self._tlog("  ✅ .venv_train already exists — skipping.", "ok")
        else:
            self._tlog("  Creating .venv_train…", "dim")
            rc = self._run_logged_train(
                [sys.executable, "-m", "venv", ".venv_train"])
            if rc != 0:
                # ensurepip sometimes fails on Windows — retry without it
                # and bootstrap pip manually afterwards
                self._tlog("  ⚠  First attempt failed, retrying without ensurepip…", "warn")
                import shutil
                shutil.rmtree(str(venv_train), ignore_errors=True)
                rc = self._run_logged_train(
                    [sys.executable, "-m", "venv", ".venv_train", "--without-pip"])
            if rc != 0:
                self._train_failed("Failed to create .venv_train.")
                return
            self._tlog("  ✅ .venv_train created.", "ok")

        if os.name == "nt":
            t_python = venv_train / "Scripts" / "python.exe"
            t_pip    = venv_train / "Scripts" / "pip.exe"
        else:
            t_python = venv_train / "bin" / "python3"
            t_pip    = venv_train / "bin" / "pip"

        pip_cmd = [str(t_pip)] if t_pip.exists() else [str(t_python), "-m", "pip"]

        # Upgrade pip
        self._run_logged_train(pip_cmd + ["install", "--upgrade", "pip", "-q"])

        # ── Step 3: PyTorch + training deps ──────────────────
        self._set_train_bar(0.5)
        self._tlog("\n── Step 3/4: PyTorch + training packages ────────────", "info")

        # Check whether the currently installed torch is CPU-only.
        # If it is (version string ends with +cpu), we must uninstall it
        # first — otherwise pip will see "already satisfied" and keep the
        # CPU build even when given a CUDA index URL.
        try:
            _tv_proc = subprocess.run(
                [str(t_python), "-c",
                 "import torch; print(torch.__version__)"],
                capture_output=True, text=True, timeout=30,
                stdin=subprocess.DEVNULL,
                creationflags=(subprocess.CREATE_NO_WINDOW
                               if os.name == "nt" else 0)
            )
            _tv_out = (_tv_proc.stdout or "").strip()
            if "+cpu" in _tv_out:
                self._tlog(f"  ⚠  CPU-only PyTorch detected ({_tv_out}) — "
                           "uninstalling before installing CUDA build…", "warn")
                self._run_logged_train(
                    pip_cmd + ["uninstall", "torch", "torchvision",
                               "torchaudio", "-y"])
            elif _tv_out:
                self._tlog(f"  ℹ  Existing PyTorch: {_tv_out}", "dim")
        except Exception:
            pass  # torch not installed yet — that's fine

        # Pick the right PyTorch CUDA index for this Python version.
        # cu121 only has wheels for Python ≤ 3.12.
        # Python 3.13+ requires cu124 or newer.
        try:
            _pv = subprocess.run(
                [str(t_python), "-c", "import sys; print(sys.version_info[:2])"],
                capture_output=True, text=True, timeout=10,
                stdin=subprocess.DEVNULL,
                creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
            _pv_str = (_pv.stdout or "").strip()  # e.g. "(3, 13)"
        except Exception:
            _pv_str = ""

        # Python version → CUDA wheel compatibility matrix:
        #   Python ≤ 3.12  →  cu121 works
        #   Python 3.13    →  cu124 works, cu128 works
        #   Python 3.14+   →  cu128 works (cu121/cu124 have no 3.14 wheels)
        _py_minor = 0
        try:
            import re as _re
            _m = _re.search(r"3,\s*(\d+)", _pv_str)
            if _m:
                _py_minor = int(_m.group(1))
        except Exception:
            pass

        if _py_minor >= 14:
            self._tlog(f"  ℹ  Python 3.{_py_minor} detected — using cu128 index "
                       "(only cu128 has wheels for this Python version).", "dim")
            _torch_indexes = [
                ("CUDA 12.8", "https://download.pytorch.org/whl/cu128"),
                ("CUDA 12.4", "https://download.pytorch.org/whl/cu124"),
            ]
        elif _py_minor == 13:
            self._tlog("  ℹ  Python 3.13 detected — using cu128 index "
                       "(cu121 has no 3.13 wheels).", "dim")
            _torch_indexes = [
                ("CUDA 12.8", "https://download.pytorch.org/whl/cu128"),
                ("CUDA 12.4", "https://download.pytorch.org/whl/cu124"),
                ("CUDA 11.8", "https://download.pytorch.org/whl/cu118"),
            ]
        else:
            _torch_indexes = [
                ("CUDA 12.1", "https://download.pytorch.org/whl/cu121"),
                ("CUDA 12.8", "https://download.pytorch.org/whl/cu128"),
                ("CUDA 12.4", "https://download.pytorch.org/whl/cu124"),
                ("CUDA 11.8", "https://download.pytorch.org/whl/cu118"),
            ]

        rc = 1
        for _label, _index in _torch_indexes:
            self._tlog(f"  Installing PyTorch ({_label}) — ~2 GB download…", "dim")
            rc = self._run_logged_train(
                pip_cmd + ["install", "torch", "torchvision", "torchaudio",
                           "--index-url", _index])
            if rc == 0:
                self._tlog(f"  ✅ PyTorch installed from {_label} index.", "ok")
                break
            self._tlog(f"  ⚠  {_label} index had no matching wheels — trying next…", "warn")

        # Verify CUDA — capture output so we can read the result
        self._tlog("\n  Verifying CUDA availability…", "dim")
        cuda_ok = False
        try:
            _ck_kw: dict = dict(
                capture_output=True, text=True, timeout=60,
                stdin=subprocess.DEVNULL,
            )
            if os.name == "nt":
                _ck_kw["creationflags"] = (subprocess.CREATE_NO_WINDOW |
                                           subprocess.CREATE_NEW_PROCESS_GROUP)
            _cuda_proc = subprocess.run(
                [str(t_python), "-c",
                 "import torch; v=torch.cuda.is_available(); "
                 "print('CUDA available:', v); "
                 "print('PyTorch version:', torch.__version__)"],
                **_ck_kw)
            _out = (_cuda_proc.stdout or "") + (_cuda_proc.stderr or "")
            for _line in _out.splitlines():
                if _line.strip():
                    self._tlog(f"  {_line.strip()}", "dim")
            cuda_ok = "CUDA available: True" in _out
        except Exception as _e:
            self._tlog(f"  ⚠  CUDA check failed: {_e}", "warn")

        if cuda_ok:
            self._tlog("  ✅ CUDA is available — GPU training is enabled!", "ok")
        else:
            self._tlog("", "")
            self._tlog("  ✗  CUDA NOT available  (torch.cuda.is_available() = False)", "err")
            self._tlog("  PyTorch installed but cannot see your GPU.", "err")
            self._tlog("", "")

            # Diagnose: do we have nvcc (CUDA Toolkit) at all?
            _nvcc_present = False
            try:
                _nv = subprocess.run(
                    ["nvcc", "--version"], capture_output=True, text=True,
                    timeout=10, stdin=subprocess.DEVNULL,
                    creationflags=(subprocess.CREATE_NO_WINDOW
                                   if os.name == "nt" else 0))
                _nvcc_present = _nv.returncode == 0
            except Exception:
                pass

            if _nvcc_present:
                # CUDA Toolkit is installed — PyTorch got the CPU build
                self._tlog("  Root cause: A CPU-only PyTorch build was installed.", "err")
                self._tlog("  CUDA Toolkit is present (nvcc ✓) but pip cached", "err")
                self._tlog("  the CPU wheel.  Click 'Start Training Setup' again —", "err")
                self._tlog("  the launcher will now auto-uninstall and reinstall", "err")
                self._tlog("  the correct CUDA build automatically.", "err")
            else:
                self._tlog("  Root cause: CUDA Toolkit is almost certainly not installed.", "err")
                self._tlog("  Your GPU driver alone is not enough — PyTorch also needs", "err")
                self._tlog("  the CUDA Toolkit (a separate NVIDIA package).", "err")
                self._tlog("", "")
                self._tlog("  ► Step 1: Install CUDA Toolkit 12.1 from NVIDIA:", "warn")
                self._tlog("    https://developer.nvidia.com/cuda-12-1-0-download-archive", "warn")
                self._tlog("  ► Step 2: Restart your PC.", "warn")
                self._tlog("  ► Step 3: Re-open this launcher and click Start Training Setup.", "warn")

            self._tlog("", "")
            self._tlog("  Skipping Unsloth install (it requires CUDA and will crash", "warn")
            self._tlog("  with 'No NVIDIA GPU found' if CUDA is missing).", "warn")
            self._train_failed("CUDA not available — click Start Training Setup to retry.")
            return

        self._tlog("\n  Installing Unsloth, PEFT, TRL, transformers…", "dim")
        rc = self._run_logged_train(
            pip_cmd + ["install", "-r", "requirements_training.txt"])
        if rc != 0:
            self._tlog("  ⚠  Some training packages may be missing.", "warn")
        else:
            self._tlog("  ✅ Training packages installed.", "ok")

        # ── Step 4: Dataset ───────────────────────────────────
        self._set_train_bar(0.8)
        self._tlog("\n── Step 4/4: Dataset ────────────────────────────────", "info")
        if "Skip" in ds_choice:
            self._tlog("  Skipped — add your data to training/data/ manually.", "dim")
        else:
            source = "code_alpaca" if "Code" in ds_choice else "alpaca"
            self._tlog(f"  Downloading {ds_choice}…", "dim")
            rc = self._run_logged_train(
                [str(t_python), "training/prepare_dataset.py",
                 "--source", source,
                 "--output", "training/data/train.jsonl"])
            if rc == 0:
                self._tlog("  ✅ Dataset saved to training/data/train.jsonl", "ok")
            else:
                self._tlog("  ⚠  Dataset download failed. Try again when online.", "warn")

        # ── Done ─────────────────────────────────────────────
        self._set_train_bar(1.0)
        self._tlog("\n" + "═" * 52, "ok")
        self._tlog("  Training setup complete!", "ok")
        self._tlog("  To fine-tune:  python training/finetune.py", "ok")
        self._tlog("═" * 52 + "\n", "ok")
        self._set_train_status("Training setup complete!", SUCCESS)
        self._busy = False
        self.after(0, lambda: self._train_btn.configure(
            state="normal", text="▶  Re-run Training Setup"))

    def _train_failed(self, reason: str):
        self._tlog(f"\n  ✗  Stopped: {reason}", "err")
        self._set_train_status(f"Failed: {reason}", DANGER)
        self._busy = False
        self.after(0, lambda: self._train_btn.configure(
            state="normal", text="▶  Retry Training Setup"))

    def _run_finetune(self):
        """Launch finetune.py in the training venv in a visible terminal."""
        try:
            if os.name == "nt":
                vt = ROOT / ".venv_train/Scripts/python.exe"
                if not vt.exists():
                    vt = Path(sys.executable)
                # Write a temp .bat — avoids cmd.exe quote-nesting issues
                # that occur when the project path contains spaces.
                bat = ROOT / "_run_finetune.bat"
                bat.write_text(
                    f'@echo off\n'
                    f'title LocalAgent — Fine-Tuning\n'
                    f'cd /d "{ROOT}"\n'
                    f'echo Starting fine-tuning with {vt.name}...\n'
                    f'echo.\n'
                    f'"{vt}" training\\finetune.py\n'
                    f'echo.\n'
                    f'echo Fine-tuning finished.  Press any key to close.\n'
                    f'pause > nul\n',
                    encoding="utf-8",
                )
                subprocess.Popen(
                    ["cmd", "/c", "start", "LocalAgent Fine-Tune",
                     "/wait", str(bat)],
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    cwd=str(ROOT),
                )
            else:
                vt = ROOT / ".venv_train/bin/python3"
                if not vt.exists():
                    vt = Path(sys.executable)
                subprocess.Popen(
                    ["bash", "-c",
                     f'cd "{ROOT}" && "{vt}" training/finetune.py;'
                     f' read -p "Fine-tuning finished. Press Enter to close…"'],
                )
        except Exception as exc:
            self._tlog(f"\n  ✗  Could not launch finetune: {exc}", "err")

    # ── Misc ──────────────────────────────────────────────────

    def _center(self, w: int, h: int):
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    app = LauncherApp()
    app.mainloop()
