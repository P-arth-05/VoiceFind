"""Dense index over FAISS (ARCHITECTURE.md §16, §11).

`IndexFlatIP` with L2-normalized vectors gives exact cosine similarity. Exact search is chosen
deliberately: at personal-corpus scale it is affordable, and it removes ANN approximation as an
uncontrolled variable in the retrieval comparisons (§10).

Persistence uses FAISS's own `write_index`/`read_index` (binary, not pickle — safe per §11) plus
a JSON sidecar for the chunk-id mapping and the embedding model name. The index holds vectors and
ids only; chunk text lives in the sqlite store (§4).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import faiss
import numpy as np

from voicefind.common.types import Chunk
from voicefind.indexing.embedder import Embedder

FORMAT_VERSION = 1
SIDECAR_SUFFIX = ".meta.json"


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product == cosine similarity. Done here rather than in the
    embedder so the cosine guarantee is an index invariant that no embedder can bypass."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D array of vectors, got shape {array.shape}")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


class DenseIndex:
    def __init__(
        self,
        dimension: int,
        model_name: str,
        chunk_ids: list[str] | None = None,
        index: faiss.Index | None = None,
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self.chunk_ids: list[str] = list(chunk_ids or [])
        self._index = index if index is not None else faiss.IndexFlatIP(dimension)
        if self._index.ntotal != len(self.chunk_ids):
            raise ValueError("chunk_ids length does not match the number of indexed vectors")

    @classmethod
    def build(
        cls,
        chunks: Iterable[Chunk],
        embedder: Embedder,
        batch_size: int = 32,
    ) -> DenseIndex:
        chunk_list = list(chunks)
        index = cls(dimension=embedder.dimension, model_name=embedder.model_name)
        for start in range(0, len(chunk_list), batch_size):
            batch = chunk_list[start : start + batch_size]
            vectors = embedder.encode([chunk.text for chunk in batch])
            index.add([chunk.chunk_id for chunk in batch], vectors)
        return index

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must have the same length")
        if not chunk_ids:
            return
        prepared = normalize(vectors)
        if prepared.shape[1] != self.dimension:
            raise ValueError(
                f"expected vectors of dimension {self.dimension}, got {prepared.shape[1]}"
            )
        self._index.add(prepared)
        self.chunk_ids.extend(chunk_ids)

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosine_similarity), descending. Ties break on chunk_id so ordering
        is reproducible across runs (§10)."""
        if k <= 0 or not self.chunk_ids:
            return []

        query = normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        scores, positions = self._index.search(query, min(k, len(self.chunk_ids)))

        hits = [
            (self.chunk_ids[position], float(score))
            for score, position in zip(scores[0], positions[0])
            if position != -1
        ]
        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits

    def save(self, path: str | Path) -> None:
        """Writes the FAISS binary to `path` and its id/model sidecar to `path + .meta.json`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target))
        sidecar = {
            "format_version": FORMAT_VERSION,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "chunk_ids": self.chunk_ids,
        }
        _sidecar_path(target).write_text(json.dumps(sidecar), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> DenseIndex:
        target = Path(path)
        sidecar = json.loads(_sidecar_path(target).read_text(encoding="utf-8"))

        version = sidecar.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported dense index format version: {version!r}")

        return cls(
            dimension=sidecar["dimension"],
            model_name=sidecar["model_name"],
            chunk_ids=sidecar["chunk_ids"],
            index=faiss.read_index(str(target)),
        )


def _sidecar_path(index_path: Path) -> Path:
    return index_path.with_name(index_path.name + SIDECAR_SUFFIX)
