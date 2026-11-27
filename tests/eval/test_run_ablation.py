"""End-to-end ablation runs over a synthetic fixture corpus.

The corpus/queries/qrels here are generated in tmp_path purely to exercise the harness. They are
deliberately NOT written into `eval/dataset/`, which stays empty until the real human-authored
dataset exists (M16) — synthetic fixtures must never be mistakable for research data.
"""

import json
from pathlib import Path

import pytest

from eval.dataset_io import DatasetError, write_corpus_manifest
from eval.report import format_matrix, format_metadata, load_results, render
from eval.run_ablation import QUERY_SOURCE_ASR, QUERY_SOURCE_TYPED, RunPaths, run_ablation
from voicefind.common.config import AppConfig, ChunkingConfig, RetrievalConfig
from voicefind.pipeline.query_pipeline import Condition

CORPUS = {
    "deadlock.txt": (
        "Deadlock requires mutual exclusion, hold and wait, no preemption, and circular wait. "
        "Breaking any single condition prevents deadlock entirely."
    ),
    "paging.txt": (
        "Paging maps virtual addresses to physical frames through a page table. "
        "A page fault traps into the kernel so the missing frame can be loaded."
    ),
    "tcp.txt": (
        "TCP congestion control grows a sliding window until loss is detected. "
        "Retransmission then recovers the dropped segments."
    ),
}


@pytest.fixture
def dataset(tmp_path: Path) -> RunPaths:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in CORPUS.items():
        (corpus / name).write_text(text, encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus, list(corpus.glob("*.txt")))

    # doc_ids are path-derived (§5), so qrels must reference the same derivation.
    from voicefind.common.types import compute_doc_id

    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "query_id": "q1-typed",
                    "intent_id": "deadlock",
                    "typed_text": "deadlock circular wait conditions",
                    "reference_transcript": "deadlock circular wait conditions",
                    "asr_transcript": "dead lock circular wait conditions",
                    "asr_model": "fixture",
                },
                {
                    "query_id": "q2-typed",
                    "intent_id": "paging",
                    "typed_text": "page fault kernel frame",
                    "reference_transcript": "page fault kernel frame",
                    "asr_transcript": "page fault kernel frame",
                    "asr_model": "fixture",
                },
            ]
        ),
        encoding="utf-8",
    )

    qrels_path = tmp_path / "qrels.tsv"
    qrels_path.write_text(
        f"deadlock\t{compute_doc_id(corpus / 'deadlock.txt')}\t2\n"
        f"paging\t{compute_doc_id(corpus / 'paging.txt')}\t2\n",
        encoding="utf-8",
    )

    return RunPaths(
        corpus_manifest=manifest_path,
        queries=queries_path,
        qrels=qrels_path,
        results_dir=tmp_path / "results",
    )


def small_config() -> AppConfig:
    return AppConfig(
        chunking=ChunkingConfig(chunk_size_words=12, chunk_overlap_words=3),
        retrieval=RetrievalConfig(retrieval_pool_size=20, rerank_pool_size=10, top_k=5),
    )


def test_bm25_only_ablation_runs_without_models(dataset: RunPaths):
    """BM25-only must be evaluable with no embedder and no reranker configured (§1)."""
    payload = run_ablation(
        dataset, small_config(), conditions=(Condition.BM25_ONLY,)
    )

    assert len(payload["results"]) == 1
    result = payload["results"][0]
    assert result["condition"] == "bm25_only"
    assert result["queries_scored"] == 2
    assert result["metrics"]["recall@10"] == pytest.approx(1.0)


def test_full_condition_matrix(dataset: RunPaths, embedder, cross_encoder):
    from voicefind.retrieval.reranker import CrossEncoderReranker

    payload = run_ablation(
        dataset,
        small_config(),
        embedder=embedder,
        reranker=CrossEncoderReranker(cross_encoder),
    )

    conditions = {result["condition"] for result in payload["results"]}
    assert conditions == {"bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"}
    for result in payload["results"]:
        assert result["query_source"] == QUERY_SOURCE_TYPED
        assert result["queries_scored"] == 2


def test_typed_and_asr_sources_both_scored(dataset: RunPaths):
    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    sources = {result["query_source"] for result in payload["results"]}
    assert sources == {QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR}


def test_asr_and_typed_share_the_same_intents(dataset: RunPaths):
    """Both sources must be scored against identical intent-keyed qrels (§9)."""
    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    by_source = {result["query_source"]: result for result in payload["results"]}
    assert set(by_source[QUERY_SOURCE_TYPED]["per_query"]) == set(
        by_source[QUERY_SOURCE_ASR]["per_query"]
    )


def test_run_metadata_records_reproducibility_fields(dataset: RunPaths):
    payload = run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    metadata = payload["run_metadata"]
    assert metadata["timestamp_utc"]
    assert metadata["python_version"]
    assert metadata["config"]["chunking"]["chunk_size_words"] == 12
    assert metadata["config"]["retrieval"]["rrf_k"] == 60
    assert metadata["corpus"]["document_count"] == 3
    assert metadata["index_report"]["chunks"] > 0
    assert "git_commit" in metadata


def test_results_are_written_to_a_timestamped_directory(dataset: RunPaths):
    run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    runs = list(dataset.results_dir.iterdir())
    assert len(runs) == 1
    assert (runs[0] / "results.json").is_file()


def test_second_run_does_not_overwrite_the_first(dataset: RunPaths):
    run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))
    run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    assert len(list(dataset.results_dir.iterdir())) == 2


def test_requesting_dense_without_an_embedder_fails_loudly(dataset: RunPaths):
    """A partial matrix must not be silently produced (§9)."""
    with pytest.raises(DatasetError, match="not configured"):
        run_ablation(dataset, small_config(), conditions=(Condition.DENSE_ONLY,))


def test_edited_corpus_fails_the_manifest_check(dataset: RunPaths):
    corpus_root = Path(json.loads(dataset.corpus_manifest.read_text(encoding="utf-8"))["root"])
    (corpus_root / "deadlock.txt").write_text("replaced content", encoding="utf-8")

    with pytest.raises(DatasetError, match="different corpus"):
        run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))


def test_unjudged_query_fails_loudly(dataset: RunPaths):
    dataset.qrels.write_text("deadlock\tsome-doc\t2\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="no relevance judgments"):
        run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))


def test_missing_asr_transcript_fails_rather_than_shrinking_the_query_set(dataset: RunPaths):
    rows = [json.loads(line) for line in dataset.queries.read_text(encoding="utf-8").splitlines()]
    rows[0].pop("asr_transcript")
    dataset.queries.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with pytest.raises(DatasetError, match="no asr text"):
        run_ablation(
            dataset,
            small_config(),
            conditions=(Condition.BM25_ONLY,),
            query_sources=(QUERY_SOURCE_ASR,),
        )


def test_asr_analysis_is_recorded_when_asr_source_runs(dataset: RunPaths):
    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    analysis = payload["asr_analysis"]
    assert analysis["aggregate"]["queries"] == 2
    # Fixture has one clean transcript and one with "deadlock" -> "dead lock".
    assert analysis["aggregate"]["exact_match_rate"] == pytest.approx(0.5)
    assert analysis["per_query"]["deadlock"]["differences"]
    assert analysis["per_query"]["paging"]["exact_match"] is True


def test_asr_analysis_absent_when_only_typed_runs(dataset: RunPaths):
    payload = run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    assert "asr_analysis" not in payload


def test_asr_transcript_without_reference_fails_loudly(dataset: RunPaths):
    rows = [json.loads(line) for line in dataset.queries.read_text(encoding="utf-8").splitlines()]
    rows[0].pop("reference_transcript")
    dataset.queries.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with pytest.raises(DatasetError, match="no reference_transcript"):
        run_ablation(
            dataset,
            small_config(),
            conditions=(Condition.BM25_ONLY,),
            query_sources=(QUERY_SOURCE_ASR,),
        )


def test_compare_sources_reports_deltas(dataset: RunPaths):
    from eval.run_ablation import compare_sources

    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    comparisons = compare_sources(payload)

    assert len(comparisons) == 1
    comparison = comparisons[0]
    assert comparison["condition"] == "bm25_only"
    assert set(comparison["delta"]) == set(comparison["typed"])
    for metric, delta in comparison["delta"].items():
        assert delta == pytest.approx(comparison["asr"][metric] - comparison["typed"][metric])


def test_report_includes_typed_vs_asr_section(dataset: RunPaths):
    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    rendered = render(payload)

    assert "Typed vs ASR" in rendered
    assert "delta" in rendered
    assert "corpus WER" in rendered


def test_report_includes_bootstrap_confidence_intervals(dataset: RunPaths):
    from eval.report import confidence_intervals, format_confidence_intervals

    payload = run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    intervals = confidence_intervals(payload)
    assert len(intervals) == 1
    for metric, ci in intervals[0]["metrics"].items():
        assert ci["lower"] <= ci["mean"] <= ci["upper"], metric
        assert ci["n"] == 2

    rendered = format_confidence_intervals(payload)
    assert "Bootstrap 95% CIs" in rendered
    assert "seed" in rendered


def test_report_includes_paired_asr_deltas(dataset: RunPaths):
    from eval.report import format_paired_deltas, paired_source_deltas

    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    deltas = paired_source_deltas(payload)

    assert len(deltas) == 1
    assert deltas[0]["condition"] == "bm25_only"
    for ci in deltas[0]["metrics"].values():
        assert "excludes_zero" in ci

    assert "Paired ASR - typed deltas" in format_paired_deltas(payload)


def test_render_includes_every_section_when_asr_present(dataset: RunPaths):
    payload = run_ablation(
        dataset,
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    rendered = render(payload)

    for expected in ("ndcg@10", "Bootstrap 95% CIs", "Typed vs ASR", "Paired ASR - typed deltas", "corpus WER"):
        assert expected in rendered, expected


def test_report_renders_the_full_matrix(dataset: RunPaths, embedder, cross_encoder):
    from voicefind.retrieval.reranker import CrossEncoderReranker

    run_ablation(
        dataset,
        small_config(),
        embedder=embedder,
        reranker=CrossEncoderReranker(cross_encoder),
    )
    results_dir = next(iter(dataset.results_dir.iterdir()))

    payload = load_results(results_dir)
    rendered = render(payload)

    assert "ndcg@10" in rendered
    for condition in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"):
        assert condition in rendered
    assert "chunking" in format_metadata(payload)
    assert format_matrix(payload).count("|") > 10


def test_pooling_run_needs_no_judgments_and_scores_nothing(dataset: RunPaths):
    """§15: the judgment pool is built from rankings produced BEFORE any qrels exist."""
    from dataclasses import replace

    from eval.pooling import build_pool

    payload = run_ablation(
        replace(dataset, qrels=None),
        small_config(),
        conditions=(Condition.BM25_ONLY,),
        query_sources=(QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR),
    )

    assert payload["run_metadata"]["mode"] == "pooling"
    assert payload["run_metadata"]["dataset"]["qrels"] is None
    for result in payload["results"]:
        assert result["metrics"] == {} and result["per_query"] == {}
        assert result["rankings"]
    assert build_pool(payload)


def test_scored_run_is_marked_as_scored(dataset: RunPaths):
    payload = run_ablation(dataset, small_config(), conditions=(Condition.BM25_ONLY,))

    assert payload["run_metadata"]["mode"] == "scored"
