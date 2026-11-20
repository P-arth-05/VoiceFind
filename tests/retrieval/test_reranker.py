import pytest

from voicefind.common.types import Chunk, RerankedResult
from voicefind.retrieval.reranker import (
    DEFAULT_MODEL_NAME,
    CrossEncoderReranker,
    SentenceTransformerCrossEncoder,
)

from tests.conftest import requires_model


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


CANDIDATES = [
    make_chunk("c1", "paging translates virtual addresses"),
    make_chunk("c2", "deadlock requires circular wait and mutual exclusion"),
    make_chunk("c3", "scheduling uses round robin quanta"),
]


def test_default_model_matches_architecture_choice():
    assert DEFAULT_MODEL_NAME == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_rerank_returns_reranked_results(cross_encoder):
    results = CrossEncoderReranker(cross_encoder).rerank("deadlock", CANDIDATES, k=3)

    assert all(isinstance(result, RerankedResult) for result in results)


def test_rerank_puts_the_best_candidate_first(cross_encoder):
    results = CrossEncoderReranker(cross_encoder).rerank(
        "deadlock circular wait", CANDIDATES, k=3
    )

    assert results[0].chunk_id == "c2"


def test_rerank_reorders_an_adversarial_input_order(cross_encoder):
    """The reranker must not inherit the candidate order it was given."""
    reversed_candidates = list(reversed(CANDIDATES))

    results = CrossEncoderReranker(cross_encoder).rerank(
        "deadlock circular wait", reversed_candidates, k=3
    )

    assert results[0].chunk_id == "c2"


def test_scores_are_descending(cross_encoder):
    results = CrossEncoderReranker(cross_encoder).rerank(
        "deadlock circular wait", CANDIDATES, k=3
    )

    scores = [result.cross_encoder_score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_rerank_respects_k(cross_encoder):
    results = CrossEncoderReranker(cross_encoder).rerank("deadlock", CANDIDATES, k=1)

    assert len(results) == 1


def test_rerank_with_non_positive_k(cross_encoder):
    assert CrossEncoderReranker(cross_encoder).rerank("deadlock", CANDIDATES, k=0) == []


def test_rerank_with_no_candidates(cross_encoder):
    assert CrossEncoderReranker(cross_encoder).rerank("deadlock", [], k=5) == []


def test_rerank_with_blank_query(cross_encoder):
    assert CrossEncoderReranker(cross_encoder).rerank("   ", CANDIDATES, k=5) == []


def test_native_score_adapter_exposes_cross_encoder_score(cross_encoder):
    result = CrossEncoderReranker(cross_encoder).rerank("deadlock", CANDIDATES, k=1)[0]

    assert result.native_score == result.cross_encoder_score


def test_rerank_is_deterministic(cross_encoder):
    reranker = CrossEncoderReranker(cross_encoder)

    first = reranker.rerank("deadlock wait", CANDIDATES, k=3)
    second = reranker.rerank("deadlock wait", CANDIDATES, k=3)

    assert first == second


def test_ties_break_deterministically_on_chunk_id(cross_encoder):
    identical = [make_chunk(c, "deadlock circular wait") for c in ["z", "m", "a"]]

    results = CrossEncoderReranker(cross_encoder).rerank("deadlock", identical, k=3)

    assert [result.chunk_id for result in results] == ["a", "m", "z"]


def test_scorer_returning_wrong_number_of_scores_is_rejected():
    class BrokenScorer:
        model_name = "test/broken"

        def score(self, pairs):
            return [1.0]

    with pytest.raises(ValueError, match="scores for"):
        CrossEncoderReranker(BrokenScorer()).rerank("deadlock", CANDIDATES, k=3)


def test_reranker_only_sees_candidates_it_is_given(cross_encoder):
    """§4: the reranker must never score the whole corpus — it has no index access at all."""
    reranker = CrossEncoderReranker(cross_encoder)

    assert not hasattr(reranker, "index")
    results = reranker.rerank("deadlock", CANDIDATES[:1], k=10)
    assert len(results) == 1


@requires_model
def test_real_cross_encoder_scores_relevance():
    """Opt-in (VOICEFIND_RUN_MODEL_TESTS=1): verifies the real cross-encoder works end to end."""
    reranker = CrossEncoderReranker(SentenceTransformerCrossEncoder())
    candidates = [
        make_chunk("food", "Sourdough bread needs a long fermentation period"),
        make_chunk("os", "A deadlock occurs when two threads each hold a lock the other needs"),
    ]

    results = reranker.rerank("why do my threads hang forever", candidates, k=2)

    assert results[0].chunk_id == "os"
