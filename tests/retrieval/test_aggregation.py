from voicefind.common.types import (
    AggregatedDocResult,
    Chunk,
    FusedResult,
    RerankedResult,
    RetrievalResult,
)
from voicefind.indexing.store import ChunkStore
from voicefind.retrieval.aggregation import FirstOccurrenceAggregator


def make_chunk(chunk_id: str, doc_id: str, text: str = "body") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


class StubResolver:
    def __init__(self, chunks):
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

    def get_chunks(self, chunk_ids):
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]


CHUNKS = [
    make_chunk("a1", "docA", "first passage of A"),
    make_chunk("a2", "docA", "second passage of A"),
    make_chunk("b1", "docB", "only passage of B"),
    make_chunk("c1", "docC", "only passage of C"),
]


def aggregator() -> FirstOccurrenceAggregator:
    return FirstOccurrenceAggregator(StubResolver(CHUNKS))


def retrieval(chunk_ids, scores=None):
    scores = scores or [1.0 / (i + 1) for i in range(len(chunk_ids))]
    return [
        RetrievalResult(chunk_id=cid, score=score, rank=rank, source="bm25")
        for rank, (cid, score) in enumerate(zip(chunk_ids, scores), start=1)
    ]


def test_empty_input_returns_empty():
    assert aggregator().aggregate([]) == []


def test_aggregates_to_document_results():
    results = aggregator().aggregate(retrieval(["b1"]))

    assert all(isinstance(result, AggregatedDocResult) for result in results)
    assert results[0].doc_id == "docB"


def test_first_occurrence_wins_for_duplicate_documents():
    results = aggregator().aggregate(retrieval(["a2", "a1", "b1"]))

    assert [result.doc_id for result in results] == ["docA", "docB"]
    assert results[0].supporting_passage.chunk_id == "a2"


def test_ranks_are_one_based_and_contiguous_after_dedup():
    results = aggregator().aggregate(retrieval(["a1", "a2", "b1", "c1"]))

    assert [result.rank for result in results] == [1, 2, 3]


def test_input_order_is_preserved_even_when_scores_disagree():
    """The aggregator must not re-sort: scores across conditions are incomparable (§8)."""
    items = retrieval(["b1", "c1"], scores=[0.1, 99.0])

    results = aggregator().aggregate(items)

    assert [result.doc_id for result in results] == ["docB", "docC"]


def test_score_is_carried_from_the_winning_chunk():
    items = retrieval(["a2", "a1"], scores=[0.75, 0.25])

    results = aggregator().aggregate(items)

    assert results[0].score == 0.75


def test_supporting_passage_is_the_winning_chunk():
    results = aggregator().aggregate(retrieval(["a1", "b1"]))

    assert results[0].supporting_passage.text == "first passage of A"


def test_accepts_fused_results():
    fused = [
        FusedResult(chunk_id="b1", rrf_score=0.5, contributing_ranks={"bm25": 1}),
        FusedResult(chunk_id="a1", rrf_score=0.4, contributing_ranks={"dense": 2}),
    ]

    results = aggregator().aggregate(fused)

    assert [result.doc_id for result in results] == ["docB", "docA"]
    assert results[0].score == 0.5


def test_accepts_reranked_results():
    reranked = [
        RerankedResult(chunk_id="c1", cross_encoder_score=8.5),
        RerankedResult(chunk_id="a1", cross_encoder_score=2.0),
    ]

    results = aggregator().aggregate(reranked)

    assert [result.doc_id for result in results] == ["docC", "docA"]
    assert results[0].score == 8.5


def test_accepts_raw_retriever_output_without_fusion_or_reranking():
    """BM25-only and dense-only feed the aggregator directly (§9)."""
    dense = [
        RetrievalResult(chunk_id="a1", score=0.9, rank=1, source="dense"),
        RetrievalResult(chunk_id="c1", score=0.3, rank=2, source="dense"),
    ]

    results = aggregator().aggregate(dense)

    assert [result.doc_id for result in results] == ["docA", "docC"]


def test_unresolvable_chunk_ids_are_skipped():
    results = aggregator().aggregate(retrieval(["missing", "b1"]))

    assert [result.doc_id for result in results] == ["docB"]
    assert results[0].rank == 1


def test_all_unresolvable_returns_empty():
    assert aggregator().aggregate(retrieval(["nope", "also-nope"])) == []


def test_aggregation_is_deterministic():
    items = retrieval(["a1", "b1", "a2", "c1"])
    agg = aggregator()

    assert agg.aggregate(items) == agg.aggregate(items)


def test_works_with_the_real_chunk_store():
    from voicefind.common.types import Document

    with ChunkStore() as store:
        for doc_id in ("docA", "docB"):
            store.upsert_document(
                Document(
                    doc_id=doc_id,
                    path=f"/docs/{doc_id}.txt",
                    filetype="txt",
                    content_hash="h",
                    mtime=1.0,
                )
            )
        store.replace_chunks("docA", [c for c in CHUNKS if c.doc_id == "docA"])
        store.replace_chunks("docB", [c for c in CHUNKS if c.doc_id == "docB"])

        results = FirstOccurrenceAggregator(store).aggregate(retrieval(["a2", "a1", "b1"]))

        assert [result.doc_id for result in results] == ["docA", "docB"]
        assert results[0].supporting_passage.chunk_id == "a2"
