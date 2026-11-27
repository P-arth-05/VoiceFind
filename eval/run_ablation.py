"""Ablation runner (ARCHITECTURE.md §9).

Runs the condition matrix over a frozen corpus and writes metrics plus the full resolved
configuration to a timestamped, append-only results directory. Nothing here is allowed to
quietly degrade: a missing index, model, qrel or corpus file raises instead of producing numbers
that look valid (§9's no-fabrication guardrail).

Query sources: `typed` always; `asr` only when the dataset carries transcripts (M9/M10).
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from voicefind.common.config import AppConfig
from voicefind.common.types import QueryRecord
from voicefind.indexing.store import ChunkStore
from voicefind.pipeline.index_pipeline import index_corpus
from voicefind.pipeline.query_pipeline import Condition, PoolSizes, QueryPipeline
from voicefind.chunking.sliding_window import SlidingWindowChunker
from eval.dataset_io import (
    DatasetError,
    load_corpus_manifest,
    load_qrels,
    load_queries,
    check_queries_are_judged,
)
from eval.asr_metrics import corpus_wer, transcript_diff, word_error_rate
from eval.metrics import REPORTED_METRICS, evaluate, evaluate_per_query, qrels_to_mapping, ranking_to_run_entry

logger = logging.getLogger(__name__)

QUERY_SOURCE_TYPED = "typed"
QUERY_SOURCE_ASR = "asr"


@dataclass
class RunPaths:
    corpus_manifest: Path
    queries: Path
    # None = pooling run: rankings only, before any judgments exist (§15 step 1). Nothing is
    # scored, so a pooling run can never be mistaken for a result.
    qrels: Path | None
    results_dir: Path


@dataclass
class ConditionResult:
    condition: str
    query_source: str
    queries_scored: int
    metrics: dict[str, float]
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)
    rankings: dict[str, list[str]] = field(default_factory=dict)


def query_text(record: QueryRecord, source: str) -> str | None:
    if source == QUERY_SOURCE_TYPED:
        return record.typed_text
    if source == QUERY_SOURCE_ASR:
        return record.asr_transcript
    raise ValueError(f"Unknown query source: {source!r}")


def run_ablation(
    paths: RunPaths,
    config: AppConfig,
    embedder=None,
    reranker=None,
    query_sources: tuple[str, ...] = (QUERY_SOURCE_TYPED,),
    conditions: tuple[Condition, ...] | None = None,
) -> dict:
    """Execute the condition x query-source matrix and persist results.

    Returns the same payload that is written to disk.
    """
    manifest = load_corpus_manifest(paths.corpus_manifest)
    corpus_root = Path(manifest.root)
    manifest.verify(corpus_root)

    queries = load_queries(paths.queries)
    qrels: dict[str, dict[str, int]] | None = None
    if paths.qrels is not None:
        judgments = load_qrels(paths.qrels)
        check_queries_are_judged(queries, judgments)
        qrels = qrels_to_mapping(judgments)

    store = ChunkStore()
    try:
        bundle, index_report = index_corpus(
            [corpus_root],
            store,
            chunker=SlidingWindowChunker(
                chunk_size_words=config.chunking.chunk_size_words,
                chunk_overlap_words=config.chunking.chunk_overlap_words,
            ),
            embedder=embedder,
        )
        if index_report.chunks == 0:
            raise DatasetError(
                "Indexing produced no chunks — refusing to report metrics over an empty index"
            )

        pipeline = QueryPipeline(
            bundle,
            embedder=embedder,
            reranker=reranker,
            rrf_k=config.retrieval.rrf_k,
            pools=PoolSizes(
                retrieval=config.retrieval.retrieval_pool_size,
                rerank=config.retrieval.rerank_pool_size,
                top_k=config.retrieval.top_k,
            ),
        )

        requested = list(conditions) if conditions else pipeline.available_conditions()
        unavailable = [c.value for c in requested if c not in pipeline.available_conditions()]
        if unavailable:
            raise DatasetError(
                "These conditions were requested but their components are not configured: "
                f"{', '.join(unavailable)}. Refusing to silently skip them, because a partial "
                "matrix invites comparing conditions that did not all run."
            )

        results = [
            _run_one(pipeline, requested_condition, source, queries, qrels, config)
            for source in query_sources
            for requested_condition in requested
        ]
    finally:
        store.close()

    payload = {
        "run_metadata": _run_metadata(config, paths, manifest, index_report),
        "results": [asdict(result) for result in results],
    }
    if QUERY_SOURCE_ASR in query_sources:
        payload["asr_analysis"] = analyze_asr(queries)
    _write_results(paths.results_dir, payload)
    return payload


def analyze_asr(queries: list[QueryRecord]) -> dict:
    """Per-query and aggregate ASR error analysis (ARCHITECTURE.md §9).

    WER is measured against `reference_transcript` (human ground truth), never `typed_text`.
    A query carrying an ASR transcript but no reference transcript is a dataset error and stops
    the analysis, because scoring it against the typed phrasing would silently mix transcription
    error with paraphrase (§10).
    """
    scored: dict[str, dict] = {}
    pairs: list[tuple[str, str]] = []

    for record in queries:
        if record.asr_transcript is None:
            continue
        if not record.reference_transcript:
            raise DatasetError(
                f"Query {record.query_id} has an asr_transcript but no reference_transcript; "
                "WER cannot be measured without human ground truth (§15)"
            )

        result = word_error_rate(record.reference_transcript, record.asr_transcript)
        scored[record.intent_id] = {
            "query_id": record.query_id,
            "asr_model": record.asr_model,
            **result.as_dict(),
            "differences": transcript_diff(record.reference_transcript, record.asr_transcript),
        }
        pairs.append((record.reference_transcript, record.asr_transcript))

    if not pairs:
        raise DatasetError(
            "ASR source requested but no query carries an asr_transcript"
        )

    return {"aggregate": corpus_wer(pairs), "per_query": scored}


def compare_sources(payload: dict) -> list[dict]:
    """Typed vs. ASR per condition: the headline research comparison (§9).

    Deltas are reported, never collapsed into a single "ASR is X% worse" claim, and per-query
    WER is carried alongside so degradation can be traced to specific transcription errors.
    """
    by_key = {(r["condition"], r["query_source"]): r for r in payload["results"]}
    conditions = sorted({condition for condition, _ in by_key})

    comparisons: list[dict] = []
    for condition in conditions:
        typed = by_key.get((condition, QUERY_SOURCE_TYPED))
        asr = by_key.get((condition, QUERY_SOURCE_ASR))
        if typed is None or asr is None:
            continue
        comparisons.append(
            {
                "condition": condition,
                "typed": typed["metrics"],
                "asr": asr["metrics"],
                "delta": {
                    metric: asr["metrics"][metric] - typed["metrics"][metric]
                    for metric in typed["metrics"]
                },
            }
        )
    return comparisons


def _run_one(
    pipeline: QueryPipeline,
    condition: Condition,
    source: str,
    queries: list[QueryRecord],
    qrels: dict[str, dict[str, int]] | None,
    config: AppConfig,
) -> ConditionResult:
    run: dict[str, dict[str, float]] = {}
    rankings: dict[str, list[str]] = {}

    for record in queries:
        text = query_text(record, source)
        if text is None:
            raise DatasetError(
                f"Query {record.query_id} has no {source} text. Every query must exist in every "
                "evaluated source, or the two sources would be scored over different query sets."
            )
        # Filters stay off in the primary conditions (§6).
        ranked = pipeline.search(text, condition=condition, k=config.retrieval.top_k)
        run[record.intent_id] = ranking_to_run_entry(ranked)
        rankings[record.intent_id] = [result.doc_id for result in ranked]

    return ConditionResult(
        condition=condition.value,
        query_source=source,
        queries_scored=len(run),
        metrics=(
            {} if qrels is None
            else {k: float(v) for k, v in evaluate(run, qrels, REPORTED_METRICS).items()}
        ),
        per_query={} if qrels is None else evaluate_per_query(run, qrels, REPORTED_METRICS),
        rankings=rankings,
    )


def _run_metadata(config: AppConfig, paths: RunPaths, manifest, index_report) -> dict:
    """Everything needed to reproduce or reject a comparison later (§9)."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mode": "pooling" if paths.qrels is None else "scored",
        "metrics": [] if paths.qrels is None else list(REPORTED_METRICS),
        "corpus": {
            "manifest": str(paths.corpus_manifest),
            "root": manifest.root,
            "document_count": len(manifest.documents),
        },
        "dataset": {
            "queries": str(paths.queries),
            "qrels": None if paths.qrels is None else str(paths.qrels),
        },
        "index_report": asdict(index_report),
        "config": {
            "chunking": asdict(config.chunking),
            "retrieval": asdict(config.retrieval),
            "ingestion": asdict(config.ingestion),
        },
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError, FileNotFoundError):
        logger.warning("Could not determine git commit; run provenance will be incomplete")
        return None


def _write_results(results_dir: Path, payload: dict) -> Path:
    """One timestamped subdirectory per run — never overwrite a previous run (§9)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path(results_dir) / stamp
    suffix = 1
    while target.exists():
        suffix += 1
        target = Path(results_dir) / f"{stamp}-{suffix}"
    target.mkdir(parents=True)

    (target / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
