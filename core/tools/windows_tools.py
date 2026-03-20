"""
windows_tools.py
────────────────
Windows GUI automation and system interaction tools.

To add a new Windows tool:
  1. Define your function below
  2. Decorate it with @tool(...)
  3. It appears automatically in the agent's toolbox — no other files to edit.

Dependencies (install via pip if needed):
  pip install pyautogui pywin32 pillow

These are loaded lazily so the app still starts if they're missing.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from core.tools.tool_registry import ToolRegistry, tool

logger = logging.getLogger(__name__)

# Only register Windows tools on Windows
if os.name != "nt":
    logger.debug("windows_tools.py: non-Windows platform — tools not registered.")
else:
    # ── screenshot ────────────────────────────────────────────

    @tool(
        name="take_screenshot",
        description=(
            "Captures a screenshot of the current screen and saves it to a file. "
            "Returns the path to the saved image."
        ),
        parameters={
            "type": "object",
            "properties": {
                "save_path": {
                    "type": "string",
                    "description": "Where to save the PNG. Defaults to Desktop/screenshot.png.",
                },
            },
            "required": [],
        },
    )
    def take_screenshot(args: dict) -> str:
        try:
            import pyautogui
            save_path = args.get("save_path") or str(
                Path.home() / "Desktop" / "screenshot.png"
            )
            img = pyautogui.screenshot()
            img.save(save_path)
            return f"Screenshot saved to: {save_path}"
        except ImportError:
            return "[ToolError] pyautogui not installed. Run: pip install pyautogui pillow"
        except Exception as exc:
            return f"[ToolError] Screenshot failed: {exc}"

    # ── type_text ─────────────────────────────────────────────

    @tool(
        name="type_text",
        description=(
            "Types text into whatever window is currently focused. "
            "Useful for filling forms or writing in other apps."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text":        {"type": "string",  "description": "Text to type."},
                "delay_ms":    {"type": "integer", "description": "Delay between keystrokes in ms (default 50)."},
                "press_enter": {"type": "boolean", "description": "Press Enter after typing (default false)."},
            },
            "required": ["text"],
        },
    )
    def type_text(args: dict) -> str:
        try:
            import pyautogui
            text      = args["text"]
            delay_sec = args.get("delay_ms", 50) / 1000.0
            pyautogui.write(text, interval=delay_sec)
            if args.get("press_enter"):
                pyautogui.press("enter")
            return f"Typed {len(text)} characters."
        except ImportError:
            return "[ToolError] pyautogui not installed. Run: pip install pyautogui"
        except Exception as exc:
            return f"[ToolError] type_text failed: {exc}"

    # ── open_application ──────────────────────────────────────

    @tool(
        name="open_application",
        description=(
            "Opens a Windows application or file. "
            "Examples: 'notepad', 'calc', 'C:/Users/Lewis/report.docx', a URL."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Application name, file path, or URL to open.",
                },
            },
            "required": ["target"],
        },
    )
    def open_application(args: dict) -> str:
        target = args.get("target", "")
        if not target:
            return "[ToolError] No target specified."
        try:
            os.startfile(target)
            return f"Opened: {target}"
        except Exception as exc:
            return f"[ToolError] Could not open '{target}': {exc}"

    # ── get_clipboard ─────────────────────────────────────────

    @tool(
        name="get_clipboard",
        description="Returns the current text content of the Windows clipboard.",
        parameters={
            "type":       "object",
            "properties": {},
            "required":   [],
        },
    )
    def get_clipboard(args: dict) -> str:
        try:
            import win32clipboard
            win32clipboard.OpenClipboard()
            try:
                data = win32clipboard.GetClipboardData()
            finally:
                win32clipboard.CloseClipboard()
            return str(data)[:4000]
        except ImportError:
            # Fallback using tkinter
            try:
                import tkinter as tk
                root = tk.Tk()
                root.withdraw()
                content = root.clipboard_get()
                root.destroy()
                return content[:4000]
            except Exception as exc2:
                return f"[ToolError] Could not read clipboard: {exc2}"
        except Exception as exc:
            return f"[ToolError] get_clipboard failed: {exc}"

    # ── set_clipboard ─────────────────────────────────────────

    @tool(
        name="set_clipboard",
        description="Writes text to the Windows clipboard.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to copy to clipboard."},
            },
            "required": ["text"],
        },
    )
    def set_clipboard(args: dict) -> str:
        text = args.get("text", "")
        try:
            import tkinter as tk
            root = tk.Tk()
            root.withdraw()
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
            root.destroy()
            return f"Copied {len(text)} characters to clipboard."
        except Exception as exc:
            return f"[ToolError] set_clipboard failed: {exc}"

    # ── list_windows ──────────────────────────────────────────

    @tool(
        name="list_open_windows",
        description=(
            "Lists all currently open application windows by title. "
            "Useful for finding which apps are running."
        ),
        parameters={
            "type":       "object",
            "properties": {},
            "required":   [],
        },
    )
    def list_open_windows(args: dict) -> str:
        try:
            import win32gui
            titles: list[str] = []

            def _enum_handler(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd)
                    if title:
                        titles.append(title)

            win32gui.EnumWindows(_enum_handler, None)
            if not titles:
                return "No visible windows found."
            return "\n".join(titles[:50])
        except ImportError:
            # Fallback: use tasklist
            try:
                r = subprocess.run(
                    ["tasklist", "/fo", "list"],
                    capture_output=True, text=True, timeout=10,
                )
                return r.stdout[:3000] if r.returncode == 0 else "[ToolError] tasklist failed"
            except Exception as exc2:
                return f"[ToolError] list_open_windows: {exc2}"
        except Exception as exc:
            return f"[ToolError] list_open_windows: {exc}"

    # ── run_powershell_hidden ─────────────────────────────────
    # (This supplements terminal_tools.py with a no-window variant)

    @tool(
        name="run_powershell_hidden",
        description=(
            "Runs a PowerShell command silently (no console window appears). "
            "Good for background system tasks. Returns stdout + stderr."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "PowerShell command to run."},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)."},
            },
            "required": ["command"],
        },
    )
    def run_powershell_hidden(args: dict) -> str:
        cmd     = args.get("command", "")
        timeout = args.get("timeout", 30)
        if not cmd:
            return "[ToolError] No command provided."
        try:
            result = subprocess.run(
                ["powershell", "-NonInteractive", "-NoProfile", "-Command", cmd],
                capture_output=True, text=True, timeout=timeout,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (result.stdout or "") + (result.stderr or "")
            return out[:6000] or "(no output)"
        except subprocess.TimeoutExpired:
            return f"[ToolError] Command timed out after {timeout}s."
        except Exception as exc:
            return f"[ToolError] run_powershell_hidden: {exc}"

    logger.debug("windows_tools: %d tools registered.", 7)
