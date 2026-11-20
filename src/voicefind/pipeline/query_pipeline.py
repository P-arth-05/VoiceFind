"""Query orchestration — the canonical implementation of ARCHITECTURE.md §9's four conditions.

Each condition is a different subset of the same stages, selected by configuration:

    BM25_ONLY      BM25                      -> filter? -> aggregate
    DENSE_ONLY     Dense                     -> filter? -> aggregate
    HYBRID_RRF     BM25 + Dense -> RRF       -> filter? -> aggregate
    HYBRID_RERANK  BM25 + Dense -> RRF -> CE -> filter? -> aggregate

Answer generation and TTS are deliberately absent: retrieval is a complete product on its own and
must work with no LLM or speech backend configured (§1, §12). M13/M14 consume this output, they
do not sit inside it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from voicefind.common.types import AggregatedDocResult, QueryFilters
from voicefind.pipeline.index_pipeline import IndexBundle
from voicefind.retrieval.aggregation import FirstOccurrenceAggregator
from voicefind.retrieval.base import Reranker
from voicefind.retrieval.bm25_retriever import BM25Retriever
from voicefind.retrieval.dense_retriever import DenseRetriever
from voicefind.retrieval.filters import MetadataFilter
from voicefind.retrieval.fusion import RRFFuser
from voicefind.indexing.embedder import Embedder


class Condition(str, Enum):
    BM25_ONLY = "bm25_only"
    DENSE_ONLY = "dense_only"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"

    @property
    def needs_dense(self) -> bool:
        return self is not Condition.BM25_ONLY

    @property
    def needs_reranker(self) -> bool:
        return self is Condition.HYBRID_RERANK


@dataclass
class PoolSizes:
    """§16: retrieve 50-100 per retriever, fuse, rerank ~20, display ~10."""

    retrieval: int = 100
    rerank: int = 20
    top_k: int = 10


class QueryPipeline:
    def __init__(
        self,
        bundle: IndexBundle,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        pools: PoolSizes | None = None,
    ) -> None:
        self.bundle = bundle
        self.pools = pools or PoolSizes()
        self.fuser = RRFFuser(rrf_k=rrf_k)
        self.reranker = reranker
        self.aggregator = FirstOccurrenceAggregator(bundle.store)
        self.metadata_filter = MetadataFilter(bundle.store)

        self.bm25 = BM25Retriever(bundle.bm25)
        self.dense = (
            DenseRetriever(bundle.dense, embedder)
            if bundle.dense is not None and embedder is not None
            else None
        )

    def available_conditions(self) -> list[Condition]:
        return [
            condition
            for condition in Condition
            if (self.dense is not None or not condition.needs_dense)
            and (self.reranker is not None or not condition.needs_reranker)
        ]

    def search(
        self,
        query: str,
        condition: Condition = Condition.HYBRID_RERANK,
        k: int | None = None,
        filters: QueryFilters | None = None,
    ) -> list[AggregatedDocResult]:
        self._require_stages(condition)
        top_k = self.pools.top_k if k is None else k
        if top_k <= 0 or not query.strip():
            return []

        ranked = self._ranked_chunks(query, condition)
        if filters is not None:
            ranked = self.metadata_filter.apply(ranked, filters)
        return self.aggregator.aggregate(ranked)[:top_k]

    def _ranked_chunks(self, query: str, condition: Condition):
        pool = self.pools.retrieval

        if condition is Condition.BM25_ONLY:
            return self.bm25.retrieve(query, pool)
        if condition is Condition.DENSE_ONLY:
            return self.dense.retrieve(query, pool)

        fused = self.fuser.fuse(
            [self.bm25.retrieve(query, pool), self.dense.retrieve(query, pool)], pool
        )
        if condition is Condition.HYBRID_RRF:
            return fused

        candidates = self.bundle.store.get_chunks(
            [item.chunk_id for item in fused[: self.pools.rerank]]
        )
        return self.reranker.rerank(query, candidates, self.pools.rerank)

    def _require_stages(self, condition: Condition) -> None:
        if condition.needs_dense and self.dense is None:
            raise ValueError(
                f"condition {condition.value} needs dense retrieval, but no dense index/embedder "
                "was configured"
            )
        if condition.needs_reranker and self.reranker is None:
            raise ValueError(
                f"condition {condition.value} needs a reranker, but none was configured"
            )
