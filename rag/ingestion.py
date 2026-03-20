"""
ingestion.py
────────────
Document ingestion pipeline.

Supported formats: .txt, .md, .py, .js, .ts, .html, .csv,
                   .json, .yaml, .pdf, .docx, .pptx

Pipeline:
  1. Load raw text from file
  2. Clean / normalize whitespace
  3. Split into overlapping chunks
  4. Pass chunks to VectorStore.add_documents()

Also provides a DirectoryWatcher that auto-re-indexes files on change.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from pathlib import Path
from typing import Callable

from config import get_config

logger = logging.getLogger(__name__)


# ── Text chunker ──────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[str]:
    """
    Split text into overlapping character-based chunks.
    Attempts to split on paragraph / sentence boundaries.
    """
    if not text.strip():
        return []

    # Prefer splitting at paragraph or sentence boundaries
    separators = ["\n\n", "\n", ". ", "! ", "? ", " "]
    chunks = []
    start  = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Walk backwards to find a clean split
            for sep in separators:
                idx = text.rfind(sep, start, end)
                if idx > start:
                    end = idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start <= 0 and end == text_len:
            break

    return chunks


# ── File loaders ──────────────────────────────────────────────

def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages  = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError("pypdf not installed. Run: pip install pypdf")


def _load_docx(path: Path) -> str:
    try:
        from docx import Document
        doc   = Document(str(path))
        parts = [para.text for para in doc.paragraphs]
        return "\n".join(parts)
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")


def _load_csv(path: Path) -> str:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(", ".join(row))
    return "\n".join(rows)


def _load_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup
        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except ImportError:
        # Fallback: strip tags with regex
        import re
        html = path.read_text(encoding="utf-8", errors="replace")
        return re.sub(r"<[^>]+>", " ", html)


_LOADERS: dict[str, Callable[[Path], str]] = {
    ".txt":   _load_text,
    ".md":    _load_text,
    ".py":    _load_text,
    ".js":    _load_text,
    ".ts":    _load_text,
    ".jsx":   _load_text,
    ".tsx":   _load_text,
    ".json":  _load_text,
    ".yaml":  _load_text,
    ".yml":   _load_text,
    ".toml":  _load_text,
    ".ini":   _load_text,
    ".csv":   _load_csv,
    ".html":  _load_html,
    ".htm":   _load_html,
    ".pdf":   _load_pdf,
    ".docx":  _load_docx,
}


# ── Main ingestion function ───────────────────────────────────

def ingest_file(
    path: str | Path,
    vector_store,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """
    Ingest a single file into the vector store.

    Returns: {"source": str, "chunks": int, "status": "ok"|"error", "message": str}
    """
    path     = Path(path).resolve()
    ext      = path.suffix.lower()
    cfg      = get_config()
    c_size   = cfg.get("rag.chunk_size",   512)
    c_overlap= cfg.get("rag.chunk_overlap", 64)

    result = {"source": str(path), "chunks": 0, "status": "ok", "message": ""}

    if not path.exists():
        result.update(status="error", message="File not found")
        return result
    if ext not in _LOADERS:
        result.update(status="error", message=f"Unsupported file type: {ext}")
        return result

    if on_progress:
        on_progress(f"Loading {path.name}…")

    try:
        loader = _LOADERS[ext]
        text   = loader(path)
    except Exception as exc:
        result.update(status="error", message=str(exc))
        return result

    if not text.strip():
        result.update(status="error", message="File appears to be empty.")
        return result

    chunks = chunk_text(text, chunk_size=c_size, overlap=c_overlap)
    if not chunks:
        result.update(status="error", message="No text chunks produced.")
        return result

    if on_progress:
        on_progress(f"Embedding {len(chunks)} chunks from {path.name}…")

    docs = [
        {
            "content":     chunk,
            "source":      str(path),
            "file_type":   ext.lstrip("."),
            "chunk_index": i,
            "timestamp":   path.stat().st_mtime,
        }
        for i, chunk in enumerate(chunks)
    ]

    # Remove old version first, then upsert new chunks
    vector_store.delete_by_source(str(path))
    added = vector_store.add_documents(docs)

    result["chunks"] = added
    result["message"] = f"Indexed {added} chunks."
    if on_progress:
        on_progress(f"✓ Indexed {path.name} ({added} chunks)")
    return result


def ingest_directory(
    directory: str | Path,
    vector_store,
    on_progress: Callable[[str], None] | None = None,
    recursive: bool = True,
) -> list[dict]:
    """Ingest all supported files in a directory."""
    cfg  = get_config()
    exts = set(cfg.get("rag.supported_extensions", list(_LOADERS.keys())))
    dir_ = Path(directory).resolve()

    if not dir_.is_dir():
        return [{"status": "error", "message": f"Not a directory: {dir_}"}]

    glob_fn = dir_.rglob if recursive else dir_.glob
    files   = [p for p in glob_fn("*") if p.suffix.lower() in exts and p.is_file()]

    results = []
    for file_path in files:
        r = ingest_file(file_path, vector_store, on_progress=on_progress)
        results.append(r)

    return results
