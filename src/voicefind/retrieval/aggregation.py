"""Chunk-to-document aggregation (ARCHITECTURE.md §8).

Retrieval produces chunk rankings; the primary relevance judgments are document-level. One fixed
rule reconciles them: **first occurrence wins**. Walking the input in its existing order, the
first chunk seen for a doc_id represents that document, and later chunks from the same document
are dropped from the ranking.

The input order is authoritative and is never re-sorted by score: RetrievalResult, FusedResult
and RerankedResult scores live on incomparable scales (BM25 vs. RRF vs. cross-encoder), so
sorting by `native_score` here would silently mean different things per condition (§5, §8).

Accepting any `RankedChunk` is what lets all four conditions share this one stage — BM25-only
and dense-only feed it raw retriever output, with no fusion or reranking in between (§9).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from voicefind.common.types import AggregatedDocResult, Chunk

logger = logging.getLogger(__name__)


class RankedChunk(Protocol):
    chunk_id: str

    @property
    def native_score(self) -> float: ...


class ChunkResolver(Protocol):
    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]: ...


class FirstOccurrenceAggregator:
    def __init__(self, resolver: ChunkResolver) -> None:
        self.resolver = resolver

    def aggregate(self, ranked_chunks: Sequence[RankedChunk]) -> list[AggregatedDocResult]:
        if not ranked_chunks:
            return []

        chunk_ids = [item.chunk_id for item in ranked_chunks]
        by_id = {chunk.chunk_id: chunk for chunk in self.resolver.get_chunks(chunk_ids)}

        aggregated: list[AggregatedDocResult] = []
        seen_docs: set[str] = set()

        for item in ranked_chunks:
            chunk = by_id.get(item.chunk_id)
            if chunk is None:
                # Index holds an id the store doesn't: stale index relative to the store.
                logger.warning("Skipping unresolvable chunk_id %s during aggregation", item.chunk_id)
                continue
            if chunk.doc_id in seen_docs:
                continue

            seen_docs.add(chunk.doc_id)
            aggregated.append(
                AggregatedDocResult(
                    doc_id=chunk.doc_id,
                    rank=len(aggregated) + 1,
                    score=item.native_score,
                    supporting_passage=chunk,
                )
            )

        return aggregated
