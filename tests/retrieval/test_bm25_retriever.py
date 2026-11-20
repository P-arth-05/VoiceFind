from voicefind.common.types import Chunk, RetrievalResult
from voicefind.indexing.bm25_index import BM25Index
from voicefind.retrieval.bm25_retriever import BM25Retriever


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


def make_retriever() -> BM25Retriever:
    return BM25Retriever(
        BM25Index.build(
            [
                make_chunk("c1", "Deadlock requires circular wait among processes"),
                make_chunk("c2", "Paging uses a page table for address translation"),
                make_chunk("c3", "Deadlock detection builds a wait for graph"),
            ]
        )
    )


def test_retrieve_returns_retrieval_results():
    results = make_retriever().retrieve("deadlock", k=5)

    assert results
    assert all(isinstance(result, RetrievalResult) for result in results)
    assert all(result.source == "bm25" for result in results)


def test_ranks_are_one_based_and_contiguous():
    results = make_retriever().retrieve("deadlock wait", k=5)

    assert [result.rank for result in results] == list(range(1, len(results) + 1))


def test_scores_are_descending():
    results = make_retriever().retrieve("deadlock wait processes", k=5)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_native_score_adapter_exposes_score():
    result = make_retriever().retrieve("deadlock", k=1)[0]

    assert result.native_score == result.score


def test_retrieve_respects_k():
    assert len(make_retriever().retrieve("deadlock", k=1)) == 1


def test_retrieve_with_no_match_returns_empty():
    assert make_retriever().retrieve("entirely unrelated vocabulary", k=5) == []


def test_retrieve_on_empty_index_returns_empty():
    assert BM25Retriever(BM25Index()).retrieve("deadlock", k=5) == []


def test_retriever_exposes_source_for_the_protocol():
    assert BM25Retriever(BM25Index()).source == "bm25"
