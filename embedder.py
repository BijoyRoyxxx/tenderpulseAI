"""
In-process CPU singleton embedder for `nomic-ai/nomic-embed-text-v1.5`.

Produces 768-dimensional L2-normalized vectors with an 8,192-token context
window, using Nomic's recommended task prefixes (`search_document:` for
tenders/RFPs and `search_query:` for B2B capability profiles).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Iterable, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-ai/nomic-embed-text-v1.5")
EMBEDDING_DIM = 768
MAX_SEQ_LENGTH = 8192


class NomicEmbedder:
    """Thread-safe singleton wrapper around `nomic-ai/nomic-embed-text-v1.5` on CPU."""

    _instance: NomicEmbedder | None = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        logger.info("Loading embedding model '%s' on CPU...", model_name)
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            trust_remote_code=True,
        )
        self._model.max_seq_length = MAX_SEQ_LENGTH
        logger.info("Embedding model '%s' ready (dim=%d).", model_name, EMBEDDING_DIM)

    @classmethod
    def get_instance(cls, model_name: str = DEFAULT_EMBEDDING_MODEL) -> NomicEmbedder:
        """Return the process-wide singleton embedder instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(model_name=model_name)
        return cls._instance

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"{prefix}{text.strip()}" for text in texts]
        vectors = self._model.encode(
            prefixed,
            batch_size=8,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32).tolist()

    def embed_document(self, text: str) -> list[float]:
        """Embed a single tender/RFP/grant document into a 768-dim vector."""
        return self._encode([text], prefix="search_document: ")[0]

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed a batch of tender/RFP/grant documents."""
        return self._encode(list(texts), prefix="search_document: ")

    def embed_query(self, text: str) -> list[float]:
        """Embed a subscriber's B2B capability profile into a 768-dim query vector."""
        return self._encode([text], prefix="search_query: ")[0]

    def embed_queries(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed a batch of subscriber capability profiles."""
        return self._encode(list(texts), prefix="search_query: ")


def get_embedder() -> NomicEmbedder:
    """Convenience accessor for the singleton `NomicEmbedder`."""
    return NomicEmbedder.get_instance()


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two L2-normalized or unnormalized vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
