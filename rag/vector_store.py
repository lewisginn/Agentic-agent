"""
vector_store.py
───────────────
ChromaDB-backed local vector store.
Persisted to disk at ./data/chroma_db — survives app restarts.

Each stored chunk has:
  • id       — unique UUID
  • document — raw text
  • metadata — source, file_type, chunk_index, timestamp, …
  • embedding — dense vector from LocalEmbedder
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from config import get_config
from .embeddings import get_embedder

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Thin wrapper around a ChromaDB persistent collection.

    Usage:
        store = VectorStore()
        store.add_documents([{"content": "...", "source": "file.txt"}])
        results = store.query("What is RAG?", top_k=5)
    """

    def __init__(self) -> None:
        self._cfg        = get_config()
        self._embedder   = get_embedder()
        self._client     = None
        self._collection = None
        self._init_db()

    def _init_db(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings

            db_path = Path(self._cfg.get("rag.db_path", "./data/chroma_db")).resolve()
            db_path.mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=str(db_path),
                settings=Settings(anonymized_telemetry=False),
            )
            collection_name = self._cfg.get("rag.collection_name", "local_knowledge")
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "ChromaDB initialised: collection='%s', %d docs, path=%s",
                collection_name,
                self._collection.count(),
                db_path,
            )
        except ImportError:
            raise ImportError("chromadb not installed. Run: pip install chromadb")

    # ── Write ──────────────────────────────────────────────────

    def add_documents(self, docs: list[dict]) -> int:
        """
        Embed and store a list of document dicts.

        Each dict must have:
          "content"  — the text chunk
          "source"   — origin path / URL (used for dedup)

        Optional keys: "file_type", "chunk_index", any extra metadata.

        Returns the number of newly added documents.
        """
        if not docs:
            return 0

        texts    = [d["content"] for d in docs]
        ids      = [self._doc_id(d) for d in docs]
        metadatas = []

        for d in docs:
            meta = {
                "source":      str(d.get("source", "unknown")),
                "file_type":   str(d.get("file_type", "")),
                "chunk_index": int(d.get("chunk_index", 0)),
                "timestamp":   float(d.get("timestamp", time.time())),
            }
            # Copy any extra string / numeric metadata
            for k, v in d.items():
                if k not in ("content", "id") and isinstance(v, (str, int, float, bool)):
                    meta[k] = v
            metadatas.append(meta)

        # Compute embeddings
        embeddings = self._embedder.embed(texts)

        # Upsert (add or overwrite by id)
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Added/updated %d chunks in vector store.", len(docs))
        return len(docs)

    def delete_by_source(self, source: str) -> int:
        """Remove all chunks originating from a given source path."""
        results = self._collection.get(where={"source": source})
        ids = results.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
            logger.info("Deleted %d chunks from source: %s", len(ids), source)
        return len(ids)

    def clear(self) -> None:
        """Delete ALL documents from the collection."""
        self._collection.delete(where={})
        logger.warning("Vector store cleared.")

    # ── Read ───────────────────────────────────────────────────

    def query(self, text: str, top_k: int | None = None) -> list[dict]:
        """
        Semantic similarity search.
        Returns a list of {content, source, score, metadata} dicts.
        """
        k         = top_k or self._cfg.get("rag.top_k", 5)
        threshold = self._cfg.get("rag.similarity_threshold", 0.35)

        if self._collection.count() == 0:
            return []

        query_emb = self._embedder.embed_one(text)
        results   = self._collection.query(
            query_embeddings=[query_emb],
            n_results=min(k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        docs      = results.get("documents", [[]])[0]
        metas     = results.get("metadatas",  [[]])[0]
        distances = results.get("distances",  [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            # ChromaDB returns cosine distance (0 = identical, 2 = opposite)
            score = 1.0 - (dist / 2.0)
            if score >= threshold:
                output.append({
                    "content":  doc,
                    "source":   meta.get("source", "unknown"),
                    "score":    round(score, 4),
                    "metadata": meta,
                })

        return sorted(output, key=lambda x: x["score"], reverse=True)

    def list_sources(self) -> list[dict]:
        """Return deduplicated list of all indexed sources."""
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])
        seen = {}
        for meta in all_meta.get("metadatas", []):
            src = meta.get("source", "unknown")
            if src not in seen:
                seen[src] = meta
        return [{"source": k, **v} for k, v in seen.items()]

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _doc_id(doc: dict) -> str:
        """Generate a stable ID from source + chunk_index."""
        key = f"{doc.get('source', '')}::{doc.get('chunk_index', 0)}"
        return hashlib.sha256(key.encode()).hexdigest()[:32]
