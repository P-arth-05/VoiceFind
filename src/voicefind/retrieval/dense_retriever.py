from __future__ import annotations

from voicefind.common.types import RetrievalResult
from voicefind.indexing.dense_index import DenseIndex
from voicefind.indexing.embedder import Embedder


class DenseRetriever:
    """Wraps a DenseIndex + Embedder as a `Retriever` (ARCHITECTURE.md §5). Satisfies the same
    protocol as BM25Retriever, which is what lets the ablation conditions swap retrievers
    without separate codepaths (§1, §9)."""

    source = "dense"

    def __init__(self, index: DenseIndex, embedder: Embedder) -> None:
        if index.model_name != embedder.model_name:
            raise ValueError(
                f"index was built with embedding model {index.model_name!r} but this embedder is "
                f"{embedder.model_name!r}; vectors are not comparable — rebuild the index"
            )
        self.index = index
        self.embedder = embedder

    def retrieve(self, query: str, k: int) -> list[RetrievalResult]:
        if k <= 0 or not query.strip() or len(self.index) == 0:
            return []

        query_vector = self.embedder.encode([query])
        return [
            RetrievalResult(chunk_id=chunk_id, score=score, rank=rank, source="dense")
            for rank, (chunk_id, score) in enumerate(
                self.index.search(query_vector, k), start=1
            )
        ]
