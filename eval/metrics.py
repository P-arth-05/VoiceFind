"""Metric computation over document-level rankings (ARCHITECTURE.md §8, §9).

Wraps `ranx` for nDCG@10, MRR and Recall@{1,5,10} (primary), plus supplementary
Precision@k, F1@k and Success@k (hit_rate@k) for the course report format.

**Ranking is converted from rank, not score.** Each condition's `AggregatedDocResult.score` comes
from a different stage (BM25 / RRF / cross-encoder) on an incomparable scale, and §8 makes input
*order* the authoritative signal. Feeding raw scores to ranx would let ties or scale quirks
reorder a ranking we already decided; so a synthetic 1/rank score is used instead, which
reproduces our exact order under any scorer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from voicefind.common.types import AggregatedDocResult, RelevanceJudgment

METRICS: tuple[str, ...] = ("ndcg@10", "mrr", "recall@1", "recall@5", "recall@10")

# Supplementary, set-based metrics requested by the course report format (precision / F1 /
# "accuracy"). They are reported alongside the primary metrics above, never instead of them.
# "Accuracy" for a ranked list is Success@k (hit_rate@k): was at least one relevant document in
# the top k? Classification accuracy is undefined here because there is no fixed negative class.
SUPPLEMENTARY_METRICS: tuple[str, ...] = (
    "precision@5",
    "precision@10",
    "f1@5",
    "f1@10",
    "hit_rate@1",
    "hit_rate@5",
)

REPORTED_METRICS: tuple[str, ...] = METRICS + SUPPLEMENTARY_METRICS

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
# Fixed so a reported interval is reproducible: an interval that moves between runs of the same
# data would be impossible to cite (§9).
BOOTSTRAP_SEED = 20261120


class MetricsError(RuntimeError):
    pass


def ranking_to_run_entry(results: Sequence[AggregatedDocResult]) -> dict[str, float]:
    """One query's document ranking as {doc_id: synthetic_score}, derived from rank order."""
    return {result.doc_id: 1.0 / result.rank for result in results}


def qrels_to_mapping(
    judgments: Iterable[RelevanceJudgment],
) -> dict[str, dict[str, int]]:
    """Judgments grouped by intent_id — the join key both query sources share (§9)."""
    mapping: dict[str, dict[str, int]] = {}
    for judgment in judgments:
        mapping.setdefault(judgment.intent_id, {})[judgment.doc_id] = judgment.grade
    return mapping


def evaluate(
    run: Mapping[str, Mapping[str, float]],
    qrels: Mapping[str, Mapping[str, int]],
    metrics: Sequence[str] = METRICS,
) -> dict[str, float]:
    """Mean metric values across queries. Keys of `run` and `qrels` are intent_ids."""
    per_query = evaluate_per_query(run, qrels, metrics)
    if not per_query:
        raise MetricsError("No scored queries — refusing to report metrics over an empty run")
    return {
        metric: sum(values[metric] for values in per_query.values()) / len(per_query)
        for metric in metrics
    }


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = BOOTSTRAP_CONFIDENCE,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean of per-query metric values (§9, §10).

    With 50-100 queries the point estimate alone invites overclaiming small differences between
    conditions; this is the interval that should accompany it.
    """
    import numpy as np

    if not values:
        raise MetricsError("Cannot bootstrap an empty set of per-query values")
    if not 0 < confidence < 1:
        raise MetricsError(f"confidence must be in (0, 1), got {confidence}")

    observations = np.asarray(values, dtype=float)
    if len(observations) == 1:
        single = float(observations[0])
        return {
            "mean": single,
            "lower": single,
            "upper": single,
            "resamples": 0,
            "confidence": confidence,
            "n": 1,
            "degenerate": True,
        }

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(observations), size=(resamples, len(observations)))
    means = observations[draws].mean(axis=1)

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [tail, 1.0 - tail])
    return {
        "mean": float(observations.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "resamples": resamples,
        "confidence": confidence,
        "n": len(observations),
        "degenerate": False,
    }


def bootstrap_paired_delta_ci(
    first: Mapping[str, float],
    second: Mapping[str, float],
    confidence: float = BOOTSTRAP_CONFIDENCE,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired bootstrap for `second - first` over the same queries (keys are intent_ids).

    Paired, not independent: typed and spoken runs cover the identical query set, so resampling
    them separately would discard that pairing and inflate the interval. If the interval contains
    zero, the difference is not distinguishable from noise at this sample size.
    """
    import numpy as np

    shared = sorted(set(first) & set(second))
    if not shared:
        raise MetricsError("No shared queries between the two runs — cannot pair them")
    if set(first) != set(second):
        raise MetricsError(
            "Paired comparison requires identical query sets; "
            f"{len(set(first) ^ set(second))} queries differ"
        )

    deltas = np.array([second[key] - first[key] for key in shared], dtype=float)
    result = bootstrap_ci(deltas.tolist(), confidence=confidence, resamples=resamples, seed=seed)
    result["excludes_zero"] = bool(result["lower"] > 0 or result["upper"] < 0)
    return result


def per_query_values(
    per_query: Mapping[str, Mapping[str, float]],
    metric: str,
) -> dict[str, float]:
    return {intent_id: scores[metric] for intent_id, scores in per_query.items()}


def evaluate_per_query(
    run: Mapping[str, Mapping[str, float]],
    qrels: Mapping[str, Mapping[str, int]],
    metrics: Sequence[str] = METRICS,
) -> dict[str, dict[str, float]]:
    """Per-query metric values, which M11's bootstrap resamples over.

    A query with no retrieved documents still scores (as zeros) rather than being dropped —
    silently excluding failures would inflate every mean.
    """
    from ranx import Qrels, Run, evaluate as ranx_evaluate

    if not qrels:
        raise MetricsError("Empty qrels — cannot evaluate")

    missing = sorted(set(run) - set(qrels))
    if missing:
        raise MetricsError(
            f"Run contains intents with no judgments: {', '.join(missing)}. "
            "Scoring them would produce meaningless zeros."
        )

    scored_ids = sorted(run)
    if not scored_ids:
        return {}

    # ranx drops empty rankings, which would quietly change the denominator of every mean, so
    # zero-result queries get an explicit sentinel document that no qrel marks relevant.
    prepared_run = {
        intent_id: (dict(run[intent_id]) if run[intent_id] else {"__no_results__": 0.0})
        for intent_id in scored_ids
    }
    prepared_qrels = {
        intent_id: {doc: grade for doc, grade in qrels[intent_id].items() if grade > 0}
        for intent_id in scored_ids
    }
    unusable = [intent for intent, judged in prepared_qrels.items() if not judged]
    if unusable:
        raise MetricsError(
            f"These intents have no positively-graded documents: {', '.join(sorted(unusable))}. "
            "Recall and nDCG are undefined for them."
        )

    results = ranx_evaluate(
        Qrels(prepared_qrels),
        Run(prepared_run),
        list(metrics),
        return_mean=False,
    )

    per_query: dict[str, dict[str, float]] = {intent_id: {} for intent_id in scored_ids}
    for metric in metrics:
        values = results[metric] if len(metrics) > 1 else results
        for intent_id, value in zip(scored_ids, values):
            per_query[intent_id][metric] = float(value)
    return per_query
