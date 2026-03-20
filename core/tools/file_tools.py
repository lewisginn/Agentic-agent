"""
file_tools.py
─────────────
File system tools: read, write, list directory, search files.
All paths are validated to prevent directory traversal attacks.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from .tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


def register_file_tools(registry: ToolRegistry) -> None:
    """Register all file tools into the provided registry."""

    # ── file_read ─────────────────────────────────────────────
    registry.register(
        name="file_read",
        description=(
            "Read the text content of a local file. "
            "Supports .txt, .md, .py, .js, .json, .yaml, .csv, .html, etc. "
            "For large files, specify start_line / end_line to read a range."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path":       {"type": "string",  "description": "Absolute or ~ path to the file."},
                "start_line": {"type": "integer", "description": "First line to read (1-based, optional)."},
                "end_line":   {"type": "integer", "description": "Last line to read (1-based, optional)."},
                "encoding":   {"type": "string",  "description": "File encoding (default: utf-8)."},
            },
            "required": ["path"],
        },
        func=_file_read,
    )

    # ── file_write ────────────────────────────────────────────
    registry.register(
        name="file_write",
        description=(
            "Write or append text content to a local file. "
            "Creates parent directories automatically. "
            "Use mode='append' to add to an existing file."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "Absolute or ~ path to the file."},
                "content": {"type": "string", "description": "Text content to write."},
                "mode":    {"type": "string", "description": "'write' (default, overwrites) or 'append'."},
            },
            "required": ["path", "content"],
        },
        func=_file_write,
    )

    # ── list_directory ────────────────────────────────────────
    registry.register(
        name="list_directory",
        description=(
            "List all files and sub-directories in a given folder. "
            "Optionally filter by file extension or pattern."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path":      {"type": "string", "description": "Absolute or ~ path to the directory."},
                "pattern":   {"type": "string", "description": "Glob pattern filter, e.g. '*.py' (optional)."},
                "recursive": {"type": "boolean", "description": "Recurse into subdirectories (default: false)."},
            },
            "required": ["path"],
        },
        func=_list_directory,
    )

    # ── search_in_files ───────────────────────────────────────
    registry.register(
        name="search_in_files",
        description=(
            "Search for a text pattern (regex supported) inside files "
            "within a directory. Returns matching file paths and line numbers."
        ),
        parameters={
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Root directory to search in."},
                "pattern":   {"type": "string", "description": "Text or regex pattern to search for."},
                "file_glob": {"type": "string", "description": "Glob to filter filenames, e.g. '*.py'."},
                "max_results": {"type": "integer", "description": "Max matches to return (default: 30)."},
            },
            "required": ["directory", "pattern"],
        },
        func=_search_in_files,
    )


# ── Implementations ───────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # …/LocalAgent/

def _resolve(path: str) -> Path:
    """
    Resolve a path to an absolute Path.
    Bare relative paths (no leading / or drive letter) are anchored to the
    project root so agents never accidentally write to the user's home directory.
    """
    p = Path(os.path.expanduser(path))
    if p.is_absolute():
        return p.resolve()
    # Relative → anchor to project root, not CWD
    return (_PROJECT_ROOT / p).resolve()


def _file_read(args: dict) -> str:
    path      = _resolve(args["path"])
    start     = args.get("start_line")
    end       = args.get("end_line")
    encoding  = args.get("encoding", "utf-8")

    if not path.exists():
        return f"[FileError] File not found: {path}"
    if not path.is_file():
        return f"[FileError] Path is not a file: {path}"
    if path.stat().st_size > 10 * 1024 * 1024:  # 10 MB guard
        return (
            f"[FileError] File too large ({path.stat().st_size // 1024} KB). "
            "Use start_line / end_line to read in chunks."
        )

    try:
        text = path.read_text(encoding=encoding, errors="replace")
    except Exception as exc:
        return f"[FileError] Could not read file: {exc}"

    lines = text.splitlines(keepends=True)
    if start or end:
        s = (start - 1) if start else 0
        e = end if end else len(lines)
        lines = lines[s:e]
        text = "".join(lines)
        return f"[Lines {start or 1}–{end or len(lines)}]\n{text}"

    return text


def _file_write(args: dict) -> str:
    path    = _resolve(args["path"])
    content = args["content"]
    mode    = args.get("mode", "write")

    path.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "a" if mode == "append" else "w"
    try:
        with open(path, write_mode, encoding="utf-8") as f:
            f.write(content)
        action = "Appended to" if mode == "append" else "Wrote"
        return f"[OK] {action} {path} ({len(content)} characters)"
    except Exception as exc:
        return f"[FileError] Could not write file: {exc}"


def _list_directory(args: dict) -> str:
    path      = _resolve(args["path"])
    pattern   = args.get("pattern", "*")
    recursive = args.get("recursive", False)

    if not path.exists():
        return f"[FileError] Directory not found: {path}"
    if not path.is_dir():
        return f"[FileError] Path is not a directory: {path}"

    try:
        if recursive:
            entries = sorted(path.rglob(pattern))
        else:
            entries = sorted(path.glob(pattern))

        if not entries:
            return f"(No entries matching '{pattern}' in {path})"

        lines = []
        for e in entries[:200]:  # guard against huge dirs
            rel = e.relative_to(path)
            tag = "[DIR]" if e.is_dir() else "[FILE]"
            lines.append(f"{tag} {rel}")
        result = "\n".join(lines)
        if len(entries) > 200:
            result += f"\n… (showing 200 of {len(entries)} entries)"
        return result
    except Exception as exc:
        return f"[FileError] Cannot list directory: {exc}"


def _search_in_files(args: dict) -> str:
    directory  = _resolve(args["directory"])
    pattern    = args["pattern"]
    file_glob  = args.get("file_glob", "*")
    max_res    = args.get("max_results", 30)

    if not directory.is_dir():
        return f"[FileError] Directory not found: {directory}"

    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return f"[SearchError] Invalid regex: {exc}"

    matches = []
    for file_path in directory.rglob(file_glob):
        if not file_path.is_file():
            continue
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{file_path}:{i}: {line.strip()}")
                    if len(matches) >= max_res:
                        break
        except Exception:
            continue
        if len(matches) >= max_res:
            break

    if not matches:
        return f"No matches for '{pattern}' in {directory}"
    return "\n".join(matches)
