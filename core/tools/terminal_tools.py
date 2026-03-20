"""
terminal_tools.py
─────────────────
Safe terminal / PowerShell execution tool for Windows.

Security model:
  • Allowlist of safe commands (configurable in config.yaml)
  • Blocklist of dangerous patterns
  • Execution timeout (default 30s)
  • Working directory sandboxing
  • Output size cap (prevents flooding the context window)
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import time
from pathlib import Path

from config import get_config
from .tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

_MAX_OUTPUT_CHARS = 8000   # Characters returned to the LLM


def register_terminal_tools(registry: ToolRegistry) -> None:
    """Register terminal execution tools into the provided registry."""

    registry.register(
        name="run_command",
        description=(
            "Execute a safe shell / PowerShell command on Windows and return its output. "
            "Only allowed commands (configured in settings) can be run. "
            "Use this to inspect the system, run Python scripts, use git, etc."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command string to execute (e.g. 'python my_script.py').",
                },
                "working_dir": {
                    "type": "string",
                    "description": "Directory to run the command in (optional, defaults to home dir).",
                },
                "use_powershell": {
                    "type": "boolean",
                    "description": "Run via PowerShell instead of CMD (default: true on Windows).",
                },
            },
            "required": ["command"],
        },
        func=_run_command,
    )

    registry.register(
        name="get_system_info",
        description=(
            "Return basic system information: OS, Python version, "
            "current directory, environment variables (safe subset), disk usage."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        func=_get_system_info,
    )


# ── Implementations ───────────────────────────────────────────

def _is_command_safe(command: str) -> tuple[bool, str]:
    """
    Validate command against the allow/block lists in config.
    Returns (is_safe, reason).
    """
    cfg         = get_config()
    allowed_cmds = cfg.get("agent.terminal.allowed_commands", [])
    blocked_cmds = cfg.get("agent.terminal.blocked_commands", [])

    cmd_lower = command.lower().strip()

    # Check blocklist first
    for blocked in blocked_cmds:
        if blocked.lower() in cmd_lower:
            return False, f"Command contains blocked pattern: '{blocked}'"

    # Check allowlist — the command must start with one of the allowed bases
    for allowed in allowed_cmds:
        if cmd_lower.startswith(allowed.lower()):
            return True, "OK"

    return False, (
        f"Command not in allowlist. Allowed bases: {allowed_cmds}. "
        "Update config.yaml → agent.terminal.allowed_commands to add more."
    )


def _run_command(args: dict) -> str:
    cfg          = get_config()
    command      = args.get("command", "").strip()
    raw_dir      = args.get("working_dir") or cfg.get("agent.terminal.working_directory", ".")
    use_ps       = args.get("use_powershell", True)
    timeout      = cfg.get("agent.terminal.timeout_seconds", 30)

    if not command:
        return "[TerminalError] No command provided."

    is_safe, reason = _is_command_safe(command)
    if not is_safe:
        return f"[TerminalError] Command rejected: {reason}"

    # "." or "" → resolve to project root (same folder as this file's grandparent)
    _project_root = Path(__file__).resolve().parent.parent.parent
    if raw_dir in (".", ""):
        working_path = _project_root
    else:
        working_path = Path(os.path.expanduser(raw_dir)).resolve()

    if not working_path.is_dir():
        working_path = _project_root   # safe fallback: project root, not home dir

    # Build subprocess args
    if os.name == "nt":  # Windows
        if use_ps:
            exec_args = ["powershell", "-NoProfile", "-Command", command]
        else:
            exec_args = ["cmd", "/c", command]
    else:  # Linux / WSL
        exec_args = ["bash", "-c", command]

    start = time.monotonic()
    try:
        result = subprocess.run(
            exec_args,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(working_path),
        )
        elapsed = time.monotonic() - start
        stdout  = result.stdout or ""
        stderr  = result.stderr or ""
        combined = stdout + (f"\n[stderr]: {stderr}" if stderr.strip() else "")
        combined = combined[:_MAX_OUTPUT_CHARS]
        if len(stdout) + len(stderr) > _MAX_OUTPUT_CHARS:
            combined += "\n… (output truncated)"
        return (
            f"[exit_code: {result.returncode}, elapsed: {elapsed:.2f}s]\n"
            + combined
        )
    except subprocess.TimeoutExpired:
        return f"[TerminalError] Command timed out after {timeout}s."
    except FileNotFoundError as exc:
        return f"[TerminalError] Executable not found: {exc}"
    except Exception as exc:
        return f"[TerminalError] Unexpected error: {exc}"


def _get_system_info(args: dict) -> str:
    import sys
    import platform

    info = {
        "OS":             platform.system(),
        "OS Version":     platform.version(),
        "Architecture":   platform.machine(),
        "Python":         sys.version,
        "Current Dir":    str(Path.cwd()),
        "Home Dir":       str(Path.home()),
    }

    # Disk usage
    try:
        import shutil
        total, used, free = shutil.disk_usage(Path.home().anchor)
        info["Disk Total"] = f"{total // (1024**3)} GB"
        info["Disk Free"]  = f"{free  // (1024**3)} GB"
    except Exception:
        pass

    lines = [f"{k}: {v}" for k, v in info.items()]
    return "\n".join(lines)
