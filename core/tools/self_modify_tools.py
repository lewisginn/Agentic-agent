"""
self_modify_tools.py
────────────────────
Agentic self-improvement tools.  Allows the LocalAgent to read, analyse,
and propose edits to its own source code — with automatic backups before
any change is applied.

Safety model:
  • Every write automatically backs up the original to ./data/self_modify_backups/
  • A full change log is kept at ./data/self_modify_backups/CHANGELOG.md
  • The backup can be restored with `self_restore_backup`
  • Large-scale rewrites are prevented (max 500 lines per write)

The agent can use these tools to:
  1. Read its own source files to understand its implementation
  2. Suggest and apply targeted patches (bug-fixes, new features)
  3. Register new tool modules dynamically
  4. Reload config without a restart
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import importlib
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

from .tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────
_AGENT_ROOT   = Path(__file__).parent.parent.parent.resolve()
_BACKUP_DIR   = _AGENT_ROOT / "data" / "self_modify_backups"
_CHANGELOG    = _BACKUP_DIR / "CHANGELOG.md"
_MAX_WRITE_LEN = 32_000   # ~500 lines guard
_ALLOWED_EXTS  = {".py", ".yaml", ".yml", ".md", ".txt", ".json"}
_PROTECTED     = {                       # files the agent must NOT overwrite
    "launch.pyw", "setup.bat", "run.bat", "setup.pyw",
    "requirements.txt", "requirements_training.txt",
}


def register_self_modify_tools(registry: ToolRegistry) -> None:
    """Register all self-modification tools into the provided registry."""

    # ── self_read_source ──────────────────────────────────────
    registry.register(
        name="self_read_source",
        description=(
            "Read one of LocalAgent's own source files to understand how it works. "
            "Use this before proposing any code changes. "
            "Pass a relative path from the project root, e.g. 'core/agent_loop.py'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to the source file from the project root.",
                },
                "start_line": {"type": "integer", "description": "First line (1-based, optional)."},
                "end_line":   {"type": "integer", "description": "Last line (1-based, optional)."},
            },
            "required": ["relative_path"],
        },
        func=_self_read_source,
    )

    # ── self_list_source_files ────────────────────────────────
    registry.register(
        name="self_list_source_files",
        description=(
            "List all Python source files in LocalAgent's own codebase. "
            "Useful before deciding which file to read or modify."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subdirectory": {
                    "type": "string",
                    "description": "Optional subdirectory to list (e.g. 'core/tools'). "
                                   "Leave blank to list the full project.",
                },
            },
            "required": [],
        },
        func=_self_list_source_files,
    )

    # ── self_apply_patch ──────────────────────────────────────
    registry.register(
        name="self_apply_patch",
        description=(
            "Apply a targeted edit to one of LocalAgent's source files. "
            "A backup is created automatically before any change. "
            "The patch replaces an EXACT string in the file with new content — "
            "so 'old_text' must appear verbatim in the file. "
            "IMPORTANT: always call self_read_source first to get the exact current text."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to the source file from the project root.",
                },
                "old_text": {
                    "type": "string",
                    "description": "The exact text to replace (must appear verbatim in the file).",
                },
                "new_text": {
                    "type": "string",
                    "description": "The replacement text.",
                },
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why this change is being made.",
                },
            },
            "required": ["relative_path", "old_text", "new_text", "reason"],
        },
        func=_self_apply_patch,
    )

    # ── self_create_file ──────────────────────────────────────
    registry.register(
        name="self_create_file",
        description=(
            "Create a brand-new source file within LocalAgent's project tree. "
            "Use this to add new tool modules, utilities, or config files. "
            "Cannot overwrite existing files — use self_apply_patch for edits."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path from the project root for the new file.",
                },
                "content": {
                    "type": "string",
                    "description": "Full content of the new file.",
                },
                "reason": {
                    "type": "string",
                    "description": "Why this file is being created.",
                },
            },
            "required": ["relative_path", "content", "reason"],
        },
        func=_self_create_file,
    )

    # ── self_validate_python ──────────────────────────────────
    registry.register(
        name="self_validate_python",
        description=(
            "Syntax-check a Python source file. "
            "Always call this after self_apply_patch or self_create_file to confirm "
            "the file is syntactically valid before it can be imported."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to the Python file from the project root.",
                },
            },
            "required": ["relative_path"],
        },
        func=_self_validate_python,
    )

    # ── self_restore_backup ───────────────────────────────────
    registry.register(
        name="self_restore_backup",
        description=(
            "Restore a source file from its most recent automatic backup. "
            "Use this to undo a self_apply_patch that introduced a bug."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to the file that should be restored.",
                },
            },
            "required": ["relative_path"],
        },
        func=_self_restore_backup,
    )

    # ── self_show_diff ────────────────────────────────────────
    registry.register(
        name="self_show_diff",
        description=(
            "Show a unified diff between a source file and its last backup. "
            "Useful for reviewing what was changed by a recent self_apply_patch."
        ),
        parameters={
            "type": "object",
            "properties": {
                "relative_path": {
                    "type": "string",
                    "description": "Relative path to the source file.",
                },
            },
            "required": ["relative_path"],
        },
        func=_self_show_diff,
    )

    # ── self_reload_tools ─────────────────────────────────────
    registry.register(
        name="self_reload_tools",
        description=(
            "Hot-reload a tool module so changes take effect without restarting LocalAgent. "
            "Works for files in core/tools/. "
            "After editing a tool file, call this to activate the new version."
        ),
        parameters={
            "type": "object",
            "properties": {
                "module_relative_path": {
                    "type": "string",
                    "description": "Relative path to the tool module, e.g. 'core/tools/web_tools.py'.",
                },
            },
            "required": ["module_relative_path"],
        },
        func=_self_reload_tools,
    )


# ── Helpers ───────────────────────────────────────────────────

def _safe_resolve(relative_path: str) -> tuple[Path, str]:
    """
    Resolve a relative path within the agent root.
    Returns (absolute_path, error_message_or_empty).
    """
    try:
        full = (_AGENT_ROOT / relative_path).resolve()
    except Exception as exc:
        return Path(), f"[SelfModifyError] Invalid path: {exc}"
    # Prevent directory traversal outside the project
    try:
        full.relative_to(_AGENT_ROOT)
    except ValueError:
        return Path(), f"[SelfModifyError] Path escapes project root: {relative_path}"
    return full, ""


def _backup(path: Path) -> Path | None:
    """Create a timestamped backup of a file. Returns backup path or None."""
    if not path.exists():
        return None
    _BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{ts}__{path.relative_to(_AGENT_ROOT).as_posix().replace('/', '__')}"
    dest = _BACKUP_DIR / name
    shutil.copy2(path, dest)
    logger.info("Backed up %s → %s", path, dest)
    return dest


def _log_change(relative_path: str, reason: str, action: str, diff: str = "") -> None:
    """Append an entry to the self-modification changelog."""
    _BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts  = datetime.now().isoformat(timespec="seconds")
    sep = "─" * 60
    entry = (
        f"\n{sep}\n"
        f"[{ts}] {action}: {relative_path}\n"
        f"Reason: {reason}\n"
    )
    if diff:
        entry += f"\n```diff\n{diff}\n```\n"
    with open(_CHANGELOG, "a", encoding="utf-8") as f:
        f.write(entry)


# ── Tool implementations ──────────────────────────────────────

def _self_read_source(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    path, err = _safe_resolve(relative_path)
    if err:
        return err
    if not path.exists():
        return f"[SelfModifyError] File not found: {relative_path}"
    if path.suffix not in _ALLOWED_EXTS:
        return f"[SelfModifyError] Extension not allowed: {path.suffix}"

    start = args.get("start_line")
    end   = args.get("end_line")
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except Exception as exc:
        return f"[SelfModifyError] Cannot read file: {exc}"

    if start or end:
        s = (start - 1) if start else 0
        e = end if end else len(lines)
        lines = lines[s:e]
        header = f"# ── {relative_path}  (lines {start or 1}–{end or len(lines)}) ──\n"
    else:
        header = f"# ── {relative_path} ──\n"

    return header + "".join(lines)


def _self_list_source_files(args: dict) -> str:
    subdir = args.get("subdirectory", "").strip().lstrip("/\\")
    root   = (_AGENT_ROOT / subdir).resolve() if subdir else _AGENT_ROOT

    _, err = _safe_resolve(subdir) if subdir else (root, "")
    if err:
        return err

    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in _ALLOWED_EXTS:
            # Skip __pycache__, .venv, hidden dirs
            parts = p.relative_to(_AGENT_ROOT).parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts):
                continue
            lines.append(str(p.relative_to(_AGENT_ROOT)))

    if not lines:
        return f"(No source files found in '{subdir or '.'}')"
    return "\n".join(lines)


def _self_apply_patch(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    old_text = args["old_text"]
    new_text = args["new_text"]
    reason   = args.get("reason", "No reason provided")

    # Basic safety checks
    if len(new_text) > _MAX_WRITE_LEN:
        return (
            f"[SelfModifyError] new_text is {len(new_text)} characters — "
            f"max allowed is {_MAX_WRITE_LEN}. Split the change into smaller patches."
        )

    path, err = _safe_resolve(relative_path)
    if err:
        return err

    # Protect critical files
    if path.name in _PROTECTED:
        return f"[SelfModifyError] '{path.name}' is a protected file and cannot be modified."

    if not path.exists():
        return f"[SelfModifyError] File not found: {relative_path}"
    if path.suffix not in _ALLOWED_EXTS:
        return f"[SelfModifyError] Extension not allowed: {path.suffix}"

    original = path.read_text(encoding="utf-8")

    if old_text not in original:
        # Provide context to help the agent find the right text
        lines = original.splitlines()
        sample = "\n".join(lines[:10])
        return (
            f"[SelfModifyError] old_text not found verbatim in {relative_path}.\n"
            f"First 10 lines of file for reference:\n{sample}\n"
            "Use self_read_source to get the exact current content before patching."
        )

    backup_path = _backup(path)
    new_content = original.replace(old_text, new_text, 1)

    try:
        path.write_text(new_content, encoding="utf-8")
    except Exception as exc:
        # Attempt to restore backup
        if backup_path and backup_path.exists():
            shutil.copy2(backup_path, path)
        return f"[SelfModifyError] Write failed (original restored): {exc}"

    # Generate diff for the changelog
    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=f"a/{relative_path}",
            tofile=f"b/{relative_path}",
            n=3,
        )
    )
    _log_change(relative_path, reason, "PATCH", diff)

    return (
        f"[OK] Patched {relative_path} successfully.\n"
        f"Backup: {backup_path.name if backup_path else 'n/a'}\n"
        f"Changed {len(old_text)} → {len(new_text)} chars.\n"
        "Run self_validate_python to confirm syntax is correct."
    )


def _self_create_file(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    content = args["content"]
    reason  = args.get("reason", "No reason provided")

    if len(content) > _MAX_WRITE_LEN:
        return (
            f"[SelfModifyError] Content is {len(content)} chars — "
            f"max allowed is {_MAX_WRITE_LEN}."
        )

    path, err = _safe_resolve(relative_path)
    if err:
        return err

    if path.exists():
        return (
            f"[SelfModifyError] File already exists: {relative_path}. "
            "Use self_apply_patch to modify existing files."
        )
    if path.suffix not in _ALLOWED_EXTS:
        return f"[SelfModifyError] Extension not allowed: {path.suffix}"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except Exception as exc:
        return f"[SelfModifyError] Could not create file: {exc}"

    _log_change(relative_path, reason, "CREATE")
    return (
        f"[OK] Created {relative_path} ({len(content)} chars).\n"
        "Run self_validate_python if it's a Python file."
    )


def _self_validate_python(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    path, err = _safe_resolve(relative_path)
    if err:
        return err
    if not path.exists():
        return f"[SelfModifyError] File not found: {relative_path}"
    if path.suffix != ".py":
        return f"[SelfModifyError] Not a Python file: {relative_path}"

    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        ast.parse(source, filename=str(path))
        return f"[OK] {relative_path} — syntax is valid ({len(source.splitlines())} lines)."
    except SyntaxError as exc:
        return (
            f"[SyntaxError] {relative_path} line {exc.lineno}: {exc.msg}\n"
            f"  {exc.text or ''}"
        )


def _self_restore_backup(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    path, err = _safe_resolve(relative_path)
    if err:
        return err

    if not _BACKUP_DIR.exists():
        return "[SelfModifyError] No backups directory found."

    # Find the most recent backup for this file
    safe_name = relative_path.replace("/", "__").replace("\\", "__")
    candidates = sorted(
        [f for f in _BACKUP_DIR.iterdir() if f.name.endswith(f"__{safe_name}")],
        reverse=True,
    )

    if not candidates:
        return f"[SelfModifyError] No backup found for {relative_path}."

    latest_backup = candidates[0]
    try:
        if path.exists():
            _backup(path)   # backup the current (broken) version too
        shutil.copy2(latest_backup, path)
        _log_change(relative_path, f"Restore from {latest_backup.name}", "RESTORE")
        return f"[OK] Restored {relative_path} from backup: {latest_backup.name}"
    except Exception as exc:
        return f"[SelfModifyError] Restore failed: {exc}"


def _self_show_diff(args: dict) -> str:
    relative_path = args["relative_path"].lstrip("/\\")
    path, err = _safe_resolve(relative_path)
    if err:
        return err

    if not path.exists():
        return f"[SelfModifyError] File not found: {relative_path}"

    if not _BACKUP_DIR.exists():
        return "[SelfModifyError] No backups directory found."

    safe_name = relative_path.replace("/", "__").replace("\\", "__")
    candidates = sorted(
        [f for f in _BACKUP_DIR.iterdir() if f.name.endswith(f"__{safe_name}")],
        reverse=True,
    )

    if not candidates:
        return f"No backup found for {relative_path} — no changes recorded."

    latest = candidates[0]
    old_text = latest.read_text(encoding="utf-8", errors="replace")
    new_text = path.read_text(encoding="utf-8", errors="replace")

    diff = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"backup/{latest.name}",
            tofile=f"current/{relative_path}",
            n=4,
        )
    )
    if not diff:
        return f"No changes between current {relative_path} and latest backup."
    return diff


def _self_reload_tools(args: dict) -> str:
    relative_path = args["module_relative_path"].lstrip("/\\")
    path, err = _safe_resolve(relative_path)
    if err:
        return err

    if not path.exists():
        return f"[SelfModifyError] Module not found: {relative_path}"
    if path.suffix != ".py":
        return f"[SelfModifyError] Not a Python module: {relative_path}"

    # Convert path to dotted module name
    try:
        rel = path.relative_to(_AGENT_ROOT)
        module_name = ".".join(rel.with_suffix("").parts)
        mod = importlib.import_module(module_name)
        importlib.reload(mod)
        return (
            f"[OK] Reloaded module: {module_name}\n"
            "Note: the tool registry will still hold old function references "
            "until the agent is restarted or you call register_*_tools() again."
        )
    except Exception as exc:
        return f"[SelfModifyError] Failed to reload module: {exc}"
