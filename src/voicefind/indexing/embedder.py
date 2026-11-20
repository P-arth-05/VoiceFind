"""Embedding abstraction (ARCHITECTURE.md §16 defaults). Both index construction and query time
need the *same* model, so the model name travels with the index and is checked at retrieval time
— a mismatched embedder makes stored vectors meaningless, the dense-side equivalent of BM25's
tokenizer mismatch (§11).

The protocol exists so tests (and future ablations over embedding models) can substitute an
embedder without touching index or retriever code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    model_name: str
    dimension: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dimension)."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper: the model is only fetched/loaded on first encode, so constructing
    an index object (or importing this module) never triggers a model download."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model = None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = int(self._ensure_model().get_embedding_dimension())
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._ensure_model().encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model
