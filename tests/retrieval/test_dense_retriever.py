import pytest

from voicefind.common.types import Chunk, RetrievalResult
from voicefind.indexing.dense_index import DenseIndex
from voicefind.indexing.embedder import SentenceTransformerEmbedder
from voicefind.retrieval.dense_retriever import DenseRetriever

from tests.conftest import HashingEmbedder, requires_model


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


CHUNKS = [
    make_chunk("c1", "deadlock circular wait among processes"),
    make_chunk("c2", "paging uses a page table for translation"),
    make_chunk("c3", "deadlock detection builds a wait for graph"),
]


@pytest.fixture
def retriever(embedder) -> DenseRetriever:
    return DenseRetriever(DenseIndex.build(CHUNKS, embedder), embedder)


def test_retrieve_returns_retrieval_results(retriever: DenseRetriever):
    results = retriever.retrieve("deadlock", k=3)

    assert results
    assert all(isinstance(result, RetrievalResult) for result in results)
    assert all(result.source == "dense" for result in results)


def test_ranks_are_one_based_and_contiguous(retriever: DenseRetriever):
    results = retriever.retrieve("deadlock wait", k=3)

    assert [result.rank for result in results] == list(range(1, len(results) + 1))


def test_scores_are_descending(retriever: DenseRetriever):
    results = retriever.retrieve("deadlock circular wait", k=3)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_native_score_adapter_exposes_score(retriever: DenseRetriever):
    result = retriever.retrieve("deadlock", k=1)[0]

    assert result.native_score == result.score


def test_retrieve_respects_k(retriever: DenseRetriever):
    assert len(retriever.retrieve("deadlock", k=2)) == 2


def test_retrieve_with_blank_query_returns_empty(retriever: DenseRetriever):
    assert retriever.retrieve("", k=3) == []
    assert retriever.retrieve("   ", k=3) == []


def test_retrieve_with_non_positive_k_returns_empty(retriever: DenseRetriever):
    assert retriever.retrieve("deadlock", k=0) == []


def test_retrieve_on_empty_index_returns_empty(embedder):
    empty = DenseIndex(dimension=embedder.dimension, model_name=embedder.model_name)

    assert DenseRetriever(empty, embedder).retrieve("deadlock", k=3) == []


def test_source_is_exposed_for_the_protocol(embedder):
    empty = DenseIndex(dimension=embedder.dimension, model_name=embedder.model_name)

    assert DenseRetriever(empty, embedder).source == "dense"


def test_model_mismatch_between_index_and_embedder_is_rejected(embedder):
    index = DenseIndex.build(CHUNKS, embedder)
    other = HashingEmbedder(dimension=embedder.dimension, model_name="test/different-model")

    with pytest.raises(ValueError, match="rebuild the index"):
        DenseRetriever(index, other)


def test_bm25_and_dense_retrievers_share_the_protocol_shape(embedder):
    """The ablation conditions depend on both retrievers being interchangeable (§1, §9)."""
    from voicefind.indexing.bm25_index import BM25Index
    from voicefind.retrieval.bm25_retriever import BM25Retriever

    dense = DenseRetriever(DenseIndex.build(CHUNKS, embedder), embedder)
    sparse = BM25Retriever(BM25Index.build(CHUNKS))

    for retriever in (dense, sparse):
        results = retriever.retrieve("deadlock wait", k=3)
        assert isinstance(retriever.source, str)
        assert all(isinstance(result, RetrievalResult) for result in results)
        assert [result.rank for result in results] == list(range(1, len(results) + 1))


@requires_model
def test_real_sentence_transformer_ranks_semantically():
    """Opt-in (VOICEFIND_RUN_MODEL_TESTS=1): verifies the real embedding model works end to end
    and that semantic matching beats pure lexical overlap."""
    embedder = SentenceTransformerEmbedder()
    chunks = [
        make_chunk("os", "A deadlock happens when threads wait on each other forever"),
        make_chunk("food", "Recipe for sourdough bread with a long fermentation"),
    ]
    retriever = DenseRetriever(DenseIndex.build(chunks, embedder), embedder)

    results = retriever.retrieve("processes stuck waiting on one another", k=2)

    assert results[0].chunk_id == "os"
    assert embedder.dimension == 384
