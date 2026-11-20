import pytest

from voicefind.common.types import FusedResult, RetrievalResult
from voicefind.retrieval.fusion import DEFAULT_RRF_K, RRFFuser


def results(source: str, chunk_ids: list[str]) -> list[RetrievalResult]:
    return [
        RetrievalResult(chunk_id=chunk_id, score=1.0 / rank, rank=rank, source=source)
        for rank, chunk_id in enumerate(chunk_ids, start=1)
    ]


def test_default_rrf_k_matches_the_literature():
    assert DEFAULT_RRF_K == 60


def test_rejects_non_positive_rrf_k():
    with pytest.raises(ValueError):
        RRFFuser(rrf_k=0)


def test_fuse_returns_fused_results():
    fused = RRFFuser().fuse([results("bm25", ["a", "b"])], k=5)

    assert all(isinstance(item, FusedResult) for item in fused)


def test_single_list_preserves_its_order():
    fused = RRFFuser().fuse([results("bm25", ["a", "b", "c"])], k=5)

    assert [item.chunk_id for item in fused] == ["a", "b", "c"]


def test_chunk_in_both_lists_outranks_chunk_in_one():
    bm25 = results("bm25", ["shared", "sparse_only"])
    dense = results("dense", ["dense_only", "shared"])

    fused = RRFFuser().fuse([bm25, dense], k=5)

    assert fused[0].chunk_id == "shared"


def test_rrf_score_uses_the_formula():
    fuser = RRFFuser(rrf_k=60)

    fused = fuser.fuse([results("bm25", ["a"]), results("dense", ["a"])], k=5)

    assert fused[0].rrf_score == pytest.approx(2 * (1 / 61))


def test_rrf_ignores_raw_score_magnitude():
    """Rank-only by design: a huge raw score must not outweigh a better rank elsewhere."""
    inflated = [RetrievalResult(chunk_id="low_rank", score=10_000.0, rank=5, source="bm25")]
    modest = [RetrievalResult(chunk_id="top_rank", score=0.01, rank=1, source="dense")]

    fused = RRFFuser().fuse([inflated, modest], k=5)

    assert fused[0].chunk_id == "top_rank"


def test_contributing_ranks_record_provenance():
    bm25 = results("bm25", ["x", "shared"])
    dense = results("dense", ["shared"])

    fused = {item.chunk_id: item for item in RRFFuser().fuse([bm25, dense], k=5)}

    assert fused["shared"].contributing_ranks == {"bm25": 2, "dense": 1}
    assert fused["x"].contributing_ranks == {"bm25": 1}


def test_duplicate_source_keeps_best_rank_but_sums_both_contributions():
    first = [RetrievalResult(chunk_id="a", score=1.0, rank=3, source="dense")]
    second = [RetrievalResult(chunk_id="a", score=1.0, rank=1, source="dense")]

    fused = RRFFuser(rrf_k=60).fuse([first, second], k=5)

    assert fused[0].contributing_ranks == {"dense": 1}
    assert fused[0].rrf_score == pytest.approx(1 / 63 + 1 / 61)


def test_respects_k():
    fused = RRFFuser().fuse([results("bm25", ["a", "b", "c", "d"])], k=2)

    assert len(fused) == 2


def test_non_positive_k_returns_empty():
    assert RRFFuser().fuse([results("bm25", ["a"])], k=0) == []


def test_empty_inputs_return_empty():
    assert RRFFuser().fuse([], k=5) == []
    assert RRFFuser().fuse([[], []], k=5) == []


def test_one_empty_list_does_not_break_fusion():
    fused = RRFFuser().fuse([results("bm25", ["a", "b"]), []], k=5)

    assert [item.chunk_id for item in fused] == ["a", "b"]


def test_ties_break_deterministically_on_chunk_id():
    bm25 = [RetrievalResult(chunk_id=c, score=1.0, rank=1, source="bm25") for c in ["z", "m", "a"]]
    # All rank 1 in their own single-item lists -> identical RRF scores.
    fused = RRFFuser().fuse([[item] for item in bm25], k=5)

    assert [item.chunk_id for item in fused] == ["a", "m", "z"]


def test_fusion_is_deterministic_across_calls():
    bm25 = results("bm25", ["a", "b", "c"])
    dense = results("dense", ["c", "a", "d"])
    fuser = RRFFuser()

    first = fuser.fuse([bm25, dense], k=10)
    second = fuser.fuse([bm25, dense], k=10)

    assert [(i.chunk_id, i.rrf_score) for i in first] == [
        (i.chunk_id, i.rrf_score) for i in second
    ]


def test_scores_are_descending():
    bm25 = results("bm25", ["a", "b", "c"])
    dense = results("dense", ["c", "b", "e"])

    fused = RRFFuser().fuse([bm25, dense], k=10)

    scores = [item.rrf_score for item in fused]
    assert scores == sorted(scores, reverse=True)


def test_native_score_adapter_exposes_rrf_score():
    fused = RRFFuser().fuse([results("bm25", ["a"])], k=1)[0]

    assert fused.native_score == fused.rrf_score


def test_smaller_rrf_k_sharpens_rank_one_advantage():
    """Lower rrf_k weights top ranks more heavily — the knob's documented effect."""
    lists = [results("bm25", ["top", "second"])]

    sharp = RRFFuser(rrf_k=1).fuse(lists, k=5)
    flat = RRFFuser(rrf_k=1000).fuse(lists, k=5)

    sharp_gap = sharp[0].rrf_score - sharp[1].rrf_score
    flat_gap = flat[0].rrf_score - flat[1].rrf_score
    assert sharp_gap > flat_gap
