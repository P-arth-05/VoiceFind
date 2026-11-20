from __future__ import annotations

from voicefind.common.types import RetrievalResult
from voicefind.indexing.bm25_index import BM25Index


class BM25Retriever:
    """Wraps a BM25Index as a `Retriever` (ARCHITECTURE.md §5). Ranks are 1-based and assigned
    here; the index itself only scores."""

    source = "bm25"

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def retrieve(self, query: str, k: int) -> list[RetrievalResult]:
        return [
            RetrievalResult(chunk_id=chunk_id, score=score, rank=rank, source="bm25")
            for rank, (chunk_id, score) in enumerate(self.index.search(query, k), start=1)
        ]
