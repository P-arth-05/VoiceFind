import pytest

from eval.metrics import (
    METRICS,
    MetricsError,
    evaluate,
    evaluate_per_query,
    qrels_to_mapping,
    ranking_to_run_entry,
)
from voicefind.common.types import AggregatedDocResult, Chunk, RelevanceJudgment


def chunk(chunk_id: str, doc_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text="body",
        chunk_index=0,
        start_offset=0,
        end_offset=4,
    )


def ranking(doc_ids: list[str], scores: list[float] | None = None):
    scores = scores or [1.0] * len(doc_ids)
    return [
        AggregatedDocResult(
            doc_id=doc_id,
            rank=rank,
            score=score,
            supporting_passage=chunk(f"{doc_id}-c", doc_id),
        )
        for rank, (doc_id, score) in enumerate(zip(doc_ids, scores), start=1)
    ]


def test_metric_set_matches_architecture():
    assert METRICS == ("ndcg@10", "mrr", "recall@1", "recall@5", "recall@10")


def test_ranking_to_run_entry_derives_scores_from_rank():
    """Order, not the stage's own score, must drive the metric ranking (§8)."""
    entry = ranking_to_run_entry(ranking(["a", "b", "c"], scores=[0.1, 99.0, 0.5]))

    assert entry == {"a": 1.0, "b": 0.5, "c": 1 / 3}


def test_qrels_to_mapping_groups_by_intent():
    judgments = [
        RelevanceJudgment("i1", "docA", 2),
        RelevanceJudgment("i1", "docB", 0),
        RelevanceJudgment("i2", "docC", 1),
    ]

    assert qrels_to_mapping(judgments) == {
        "i1": {"docA": 2, "docB": 0},
        "i2": {"docC": 1},
    }


def test_perfect_ranking_scores_one():
    run = {"i1": ranking_to_run_entry(ranking(["docA"]))}
    qrels = {"i1": {"docA": 1}}

    scores = evaluate(run, qrels)

    assert scores["mrr"] == pytest.approx(1.0)
    assert scores["recall@1"] == pytest.approx(1.0)
    assert scores["ndcg@10"] == pytest.approx(1.0)


def test_relevant_document_at_rank_two_halves_mrr():
    run = {"i1": ranking_to_run_entry(ranking(["docX", "docA"]))}
    qrels = {"i1": {"docA": 1}}

    scores = evaluate(run, qrels)

    assert scores["mrr"] == pytest.approx(0.5)
    assert scores["recall@1"] == pytest.approx(0.0)
    assert scores["recall@5"] == pytest.approx(1.0)


def test_empty_ranking_scores_zero_rather_than_being_dropped():
    """A query that retrieved nothing must still count, or every mean is inflated."""
    run = {"i1": {}, "i2": ranking_to_run_entry(ranking(["docB"]))}
    qrels = {"i1": {"docA": 1}, "i2": {"docB": 1}}

    per_query = evaluate_per_query(run, qrels)
    scores = evaluate(run, qrels)

    assert per_query["i1"]["mrr"] == pytest.approx(0.0)
    assert len(per_query) == 2
    assert scores["mrr"] == pytest.approx(0.5)


def test_per_query_values_map_to_the_right_intents():
    """Regression guard: ranx returns per-query arrays in sorted-key order."""
    run = {
        "zz_perfect": ranking_to_run_entry(ranking(["docZ"])),
        "aa_rank_two": ranking_to_run_entry(ranking(["docX", "docA"])),
    }
    qrels = {"zz_perfect": {"docZ": 1}, "aa_rank_two": {"docA": 1}}

    per_query = evaluate_per_query(run, qrels)

    assert per_query["zz_perfect"]["mrr"] == pytest.approx(1.0)
    assert per_query["aa_rank_two"]["mrr"] == pytest.approx(0.5)


def test_run_with_unjudged_intent_is_rejected():
    run = {"unjudged": ranking_to_run_entry(ranking(["docA"]))}

    with pytest.raises(MetricsError, match="no judgments"):
        evaluate_per_query(run, {"other": {"docA": 1}})


def test_intent_with_no_positive_grades_is_rejected():
    run = {"i1": ranking_to_run_entry(ranking(["docA"]))}

    with pytest.raises(MetricsError, match="no positively-graded"):
        evaluate_per_query(run, {"i1": {"docA": 0}})


def test_empty_qrels_rejected():
    with pytest.raises(MetricsError, match="Empty qrels"):
        evaluate_per_query({"i1": {"docA": 1.0}}, {})


def test_evaluate_refuses_empty_run():
    with pytest.raises(MetricsError, match="No scored queries"):
        evaluate({}, {"i1": {"docA": 1}})


def test_graded_relevance_affects_ndcg():
    """Putting the highly-relevant document first must beat putting the weakly-relevant first."""
    qrels = {"i1": {"docHigh": 2, "docLow": 1}}

    good = evaluate({"i1": ranking_to_run_entry(ranking(["docHigh", "docLow"]))}, qrels)
    bad = evaluate({"i1": ranking_to_run_entry(ranking(["docLow", "docHigh"]))}, qrels)

    assert good["ndcg@10"] > bad["ndcg@10"]


def test_recall_at_k_respects_cutoffs():
    qrels = {"i1": {"docA": 1, "docB": 1}}
    run = {"i1": ranking_to_run_entry(ranking(["docA", "x", "y", "z", "w", "docB"]))}

    scores = evaluate(run, qrels)

    assert scores["recall@1"] == pytest.approx(0.5)
    assert scores["recall@5"] == pytest.approx(0.5)
    assert scores["recall@10"] == pytest.approx(1.0)


def test_supplementary_metrics_extend_but_do_not_replace_the_primary_set():
    from eval.metrics import REPORTED_METRICS, SUPPLEMENTARY_METRICS

    assert REPORTED_METRICS[: len(METRICS)] == METRICS
    assert not set(SUPPLEMENTARY_METRICS) & set(METRICS)


def test_supplementary_metrics_match_hand_computed_values():
    """Relevant {a, b}; ranking a, x, y, b, z: two relevant docs within the top 5."""
    from eval.metrics import SUPPLEMENTARY_METRICS

    run = {"q": ranking_to_run_entry(ranking(["a", "x", "y", "b", "z"]))}
    qrels = {"q": {"a": 2, "b": 1}}

    scores = evaluate_per_query(run, qrels, SUPPLEMENTARY_METRICS)["q"]

    assert scores["precision@5"] == pytest.approx(2 / 5)
    assert scores["precision@10"] == pytest.approx(2 / 10)
    # F1@5 = 2PR/(P+R) with P = 0.4, R = 1.0
    assert scores["f1@5"] == pytest.approx(2 * 0.4 * 1.0 / 1.4)
    assert scores["hit_rate@1"] == 1.0
    assert scores["hit_rate@5"] == 1.0


def test_success_at_1_is_zero_when_the_top_document_is_irrelevant():
    run = {"q": ranking_to_run_entry(ranking(["x", "a"]))}

    scores = evaluate_per_query(run, {"q": {"a": 1}}, ("hit_rate@1", "hit_rate@5"))["q"]

    assert scores == {"hit_rate@1": 0.0, "hit_rate@5": 1.0}
