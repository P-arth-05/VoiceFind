"""Retriever protocol (ARCHITECTURE.md §1, §5). The single interface shared by BM25 and dense
retrieval — what makes "BM25-only / dense-only / hybrid / hybrid+rerank" four configurations of
one pipeline instead of four codepaths.

Retrievers must not know about fusion, reranking, filtering, or RAG (§4).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from voicefind.common.types import (
    AggregatedDocResult,
    Chunk,
    FusedResult,
    RerankedResult,
    RetrievalResult,
)


class Retriever(Protocol):
    source: str

    def retrieve(self, query: str, k: int) -> list[RetrievalResult]: ...


class Fuser(Protocol):
    def fuse(
        self,
        result_lists: Sequence[Sequence[RetrievalResult]],
        k: int,
    ) -> list[FusedResult]: ...


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: Sequence[Chunk],
        k: int,
    ) -> list[RerankedResult]: ...


class RankedChunk(Protocol):
    """Satisfied structurally by RetrievalResult, FusedResult and RerankedResult alike — each
    exposes chunk_id plus a native_score adapter (§5). This is what lets the aggregator accept
    the output of any enabled retrieval stage without a condition-specific codepath."""

    chunk_id: str

    @property
    def native_score(self) -> float: ...


class Aggregator(Protocol):
    def aggregate(
        self,
        ranked_chunks: Sequence[RankedChunk],
    ) -> list[AggregatedDocResult]: ...
