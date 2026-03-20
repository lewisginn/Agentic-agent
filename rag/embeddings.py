"""
embeddings.py
─────────────
Local embedding model wrapper using sentence-transformers.
100% offline — no API keys, no network calls after initial model download.

Recommended models (fast, high quality):
  • BAAI/bge-small-en-v1.5   ~130 MB  — default, great for most tasks
  • BAAI/bge-base-en-v1.5    ~440 MB  — better quality
  • all-MiniLM-L6-v2         ~90 MB   — fastest, lighter quality
  • nomic-ai/nomic-embed-text-v1  — very high quality, larger
"""

from __future__ import annotations

import logging
import threading
from typing import List

from config import get_config

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """
    Thread-safe, lazy-loaded sentence-transformers embedder.

    The model is downloaded once (to ~/.cache/huggingface) then reused.
    Switching models at runtime triggers a reload.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self._cfg      = get_config()
        self._model    = None
        self._lock     = threading.Lock()

        self._model_name = (
            model_name or self._cfg.get("rag.embedding_model", "BAAI/bge-small-en-v1.5")
        )
        self._device = (
            device or self._cfg.get("rag.embedding_device", "cpu")
        )

    def _load(self) -> None:
        """Lazy-load the model on first use."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s on %s", self._model_name, self._device)
            self._model = SentenceTransformer(self._model_name, device=self._device)
            logger.info("Embedding model ready.")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of strings. Returns a list of float vectors.
        Batch-processes for efficiency.
        """
        if not texts:
            return []
        with self._lock:
            self._load()
            vectors = self._model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,  # cosine similarity
                batch_size=32,
            )
        return vectors.tolist()

    def embed_one(self, text: str) -> List[float]:
        """Embed a single string."""
        return self.embed([text])[0]

    def reload(self, model_name: str | None = None, device: str | None = None) -> None:
        """Swap the embedding model at runtime."""
        with self._lock:
            self._model = None
            if model_name:
                self._model_name = model_name
            if device:
                self._device = device

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        with self._lock:
            self._load()
            return self._model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name


# ── Singleton ─────────────────────────────────────────────────
_embedder: LocalEmbedder | None = None


def get_embedder() -> LocalEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = LocalEmbedder()
    return _embedder
