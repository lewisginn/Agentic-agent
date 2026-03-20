"""
retriever.py
────────────
High-level RAG interface used by the agent loop.
Combines semantic vector search with optional keyword re-ranking.
"""

from __future__ import annotations

import logging

from config import get_config
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGRetriever:
    """
    Retrieve relevant context documents for a given query.

    Supports:
      • Pure semantic (vector) search
      • Optional keyword boost (BM25-style re-ranking — future enhancement)
    """

    def __init__(self, vector_store: VectorStore | None = None) -> None:
        self._cfg   = get_config()
        self._store = vector_store or VectorStore()

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Return the most relevant document chunks for a query.

        Returns a list of dicts: [{content, source, score, metadata}, ...]
        """
        if not self._cfg.get("rag.enabled", True):
            return []

        k = top_k or self._cfg.get("rag.top_k", 5)
        try:
            results = self._store.query(query, top_k=k)
            logger.debug(
                "RAG: query='%s', retrieved %d chunks (top score=%.3f)",
                query[:80],
                len(results),
                results[0]["score"] if results else 0.0,
            )
            return results
        except Exception as exc:
            logger.error("RAG retrieval error: %s", exc)
            return []

    def format_context(self, query: str, top_k: int | None = None) -> str:
        """
        Convenience: retrieve + format as a string for the system prompt.
        """
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return ""
        parts = []
        for d in docs:
            parts.append(
                f"[Source: {d['source']} | Relevance: {d['score']:.2f}]\n{d['content']}"
            )
        return "\n\n---\n\n".join(parts)

    @property
    def store(self) -> VectorStore:
        return self._store
