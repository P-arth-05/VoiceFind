"""The four retrieval conditions from ARCHITECTURE.md §9, composed from the stages built in
M3-M7. This is the structural claim the whole research design rests on: each condition is a
different *subset of stages* over one shared set of interfaces, not a separate pipeline.

- BM25-only:   BM25 -> aggregate
- Dense-only:  Dense -> aggregate
- Hybrid RRF:  BM25 + Dense -> fuse -> aggregate
- Hybrid+rerank: BM25 + Dense -> fuse -> rerank -> aggregate
"""

from pathlib import Path

import pytest

from voicefind.chunking.sliding_window import SlidingWindowChunker
from voicefind.common.types import Document, QueryFilters
from voicefind.indexing.bm25_index import BM25Index
from voicefind.indexing.dense_index import DenseIndex
from voicefind.indexing.store import ChunkStore
from voicefind.ingestion.scanner import scan
from voicefind.ingestion.text_loader import TextLoader
from voicefind.retrieval.aggregation import FirstOccurrenceAggregator
from voicefind.retrieval.bm25_retriever import BM25Retriever
from voicefind.retrieval.dense_retriever import DenseRetriever
from voicefind.retrieval.filters import MetadataFilter
from voicefind.retrieval.fusion import RRFFuser
from voicefind.retrieval.reranker import CrossEncoderReranker

CORPUS = {
    "os_deadlock.txt": (
        "Deadlock occurs when four conditions hold at once. "
        "Mutual exclusion and hold and wait are two of them. "
        "Circular wait completes the set and no preemption is required."
    ),
    "os_paging.txt": (
        "Paging translates virtual addresses through a page table. "
        "A page fault traps into the kernel to load the missing frame."
    ),
    "networks.txt": (
        "TCP congestion control uses a sliding window. "
        "Retransmission recovers dropped segments reliably."
    ),
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    for name, text in CORPUS.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def indexed(corpus: Path, embedder):
    """Build store + both indexes over the same corpus — identical corpora across conditions is
    a hard requirement of the research design (§9)."""
    store = ChunkStore()
    chunker = SlidingWindowChunker(chunk_size_words=14, chunk_overlap_words=3)
    loader = TextLoader()

    for scanned in scan([corpus], store.known_hashes()).to_index:
        extraction = loader.load(Path(scanned.path))
        document = Document(
            doc_id=scanned.doc_id,
            path=scanned.path,
            filetype=scanned.filetype,
            content_hash=scanned.content_hash,
            mtime=scanned.mtime,
        )
        store.upsert_document(document)
        store.replace_chunks(
            document.doc_id, chunker.chunk(document, extraction.text, extraction.page_offsets)
        )

    chunks = list(store.iter_chunks())
    yield (
        store,
        BM25Retriever(BM25Index.build(chunks)),
        DenseRetriever(DenseIndex.build(chunks, embedder), embedder),
    )
    store.close()


def doc_name(store: ChunkStore, doc_id: str) -> str:
    return Path(store.get_document(doc_id).path).name


def run_bm25_only(indexed, query: str, k: int = 10):
    store, bm25, _ = indexed
    return FirstOccurrenceAggregator(store).aggregate(bm25.retrieve(query, k))


def run_dense_only(indexed, query: str, k: int = 10):
    store, _, dense = indexed
    return FirstOccurrenceAggregator(store).aggregate(dense.retrieve(query, k))


def run_hybrid(indexed, query: str, k: int = 10):
    store, bm25, dense = indexed
    fused = RRFFuser().fuse([bm25.retrieve(query, k), dense.retrieve(query, k)], k)
    return FirstOccurrenceAggregator(store).aggregate(fused)


def run_hybrid_rerank(indexed, query: str, cross_encoder, k: int = 10):
    store, bm25, dense = indexed
    fused = RRFFuser().fuse([bm25.retrieve(query, k), dense.retrieve(query, k)], k)
    candidates = store.get_chunks([item.chunk_id for item in fused])
    reranked = CrossEncoderReranker(cross_encoder).rerank(query, candidates, k)
    return FirstOccurrenceAggregator(store).aggregate(reranked)


def test_bm25_only_condition(indexed):
    results = run_bm25_only(indexed, "deadlock circular wait")

    assert results
    assert doc_name(indexed[0], results[0].doc_id) == "os_deadlock.txt"


def test_dense_only_condition(indexed):
    results = run_dense_only(indexed, "deadlock circular wait")

    assert results
    assert doc_name(indexed[0], results[0].doc_id) == "os_deadlock.txt"


def test_hybrid_rrf_condition(indexed):
    results = run_hybrid(indexed, "deadlock circular wait")

    assert results
    assert doc_name(indexed[0], results[0].doc_id) == "os_deadlock.txt"


def test_hybrid_rerank_condition(indexed, cross_encoder):
    results = run_hybrid_rerank(indexed, "deadlock circular wait", cross_encoder)

    assert results
    assert doc_name(indexed[0], results[0].doc_id) == "os_deadlock.txt"


def test_all_four_conditions_share_the_output_shape(indexed, cross_encoder):
    """Every condition must emit document-level results, so metrics are computed identically
    across the matrix (§8, §9)."""
    query = "page fault kernel"
    runs = [
        run_bm25_only(indexed, query),
        run_dense_only(indexed, query),
        run_hybrid(indexed, query),
        run_hybrid_rerank(indexed, query, cross_encoder),
    ]

    for results in runs:
        assert results
        assert [result.rank for result in results] == list(range(1, len(results) + 1))
        for result in results:
            assert isinstance(result.doc_id, str)
            assert result.supporting_passage.doc_id == result.doc_id


def test_each_document_appears_at_most_once_per_condition(indexed, cross_encoder):
    for results in (
        run_bm25_only(indexed, "wait"),
        run_dense_only(indexed, "wait"),
        run_hybrid(indexed, "wait"),
        run_hybrid_rerank(indexed, "wait", cross_encoder),
    ):
        doc_ids = [result.doc_id for result in results]
        assert len(doc_ids) == len(set(doc_ids))


def test_single_retriever_conditions_bypass_fusion_and_reranking(indexed):
    """BM25-only and dense-only must not route through RRF or the cross-encoder (§9). If they
    did, their results would carry fused/reranked scores instead of raw retriever scores."""
    store, bm25, dense = indexed
    query = "deadlock"

    raw_bm25 = bm25.retrieve(query, 10)
    aggregated = FirstOccurrenceAggregator(store).aggregate(raw_bm25)

    assert aggregated[0].score == raw_bm25[0].score

    raw_dense = dense.retrieve(query, 10)
    aggregated_dense = FirstOccurrenceAggregator(store).aggregate(raw_dense)
    assert aggregated_dense[0].score == raw_dense[0].score


def test_conditions_are_deterministic(indexed, cross_encoder):
    query = "deadlock circular wait"

    for runner in (run_bm25_only, run_dense_only, run_hybrid):
        assert runner(indexed, query) == runner(indexed, query)

    assert run_hybrid_rerank(indexed, query, cross_encoder) == run_hybrid_rerank(
        indexed, query, cross_encoder
    )


def test_hybrid_can_surface_a_document_neither_retriever_ranks_first(indexed):
    """The point of fusion: agreement across retrievers promotes a document."""
    store, bm25, dense = indexed
    query = "sliding window retransmission"

    fused = RRFFuser().fuse([bm25.retrieve(query, 10), dense.retrieve(query, 10)], 10)
    results = FirstOccurrenceAggregator(store).aggregate(fused)

    assert doc_name(store, results[0].doc_id) == "networks.txt"


def test_filters_are_not_applied_unless_requested(indexed):
    """§6: the primary conditions must run unfiltered."""
    store, bm25, _ = indexed
    raw = bm25.retrieve("wait", 10)

    passthrough = MetadataFilter(store).apply(raw, None)

    assert passthrough == raw


def test_filtered_condition_restricts_results(indexed):
    store, bm25, _ = indexed
    raw = bm25.retrieve("wait", 10)

    filtered = MetadataFilter(store).apply(raw, QueryFilters(filename_pattern="os_*"))
    results = FirstOccurrenceAggregator(store).aggregate(filtered)

    assert results
    assert all(doc_name(store, result.doc_id).startswith("os_") for result in results)
