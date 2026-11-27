"""Run the 4-condition x {typed, asr} experiment on the real dataset (ARCHITECTURE.md §9, §15).

Two phases, same command:

    # 1. Before judging: rankings only, to build the blind judgment pool.
    python -m eval.run_experiment --pooling

    # 2. After judging: the scored run that the report is generated from.
    python -m eval.run_experiment

Both verify the frozen corpus against its manifest and index it from scratch, so every condition
and both query sources see byte-identical documents.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from eval.report import render
from eval.run_ablation import QUERY_SOURCE_ASR, QUERY_SOURCE_TYPED, RunPaths, run_ablation
from voicefind.common.config import load_config
from voicefind.common.logging import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pooling", action="store_true", help="rankings only; no judgments needed")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/dataset/corpus_manifest.json"))
    parser.add_argument("--queries", type=Path, default=Path("eval/dataset/queries.jsonl"))
    parser.add_argument("--qrels", type=Path, default=Path("eval/dataset/qrels.tsv"))
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--typed-only", action="store_true")
    args = parser.parse_args(argv)

    from voicefind.indexing.embedder import SentenceTransformerEmbedder
    from voicefind.retrieval.reranker import CrossEncoderReranker, SentenceTransformerCrossEncoder

    config = load_config(args.config)
    configure_logging(config.logging)
    results_dir = args.results_dir or Path("results/pooling" if args.pooling else "results/experiment")
    sources = (QUERY_SOURCE_TYPED,) if args.typed_only else (QUERY_SOURCE_TYPED, QUERY_SOURCE_ASR)

    started = time.monotonic()
    payload = run_ablation(
        RunPaths(
            corpus_manifest=args.manifest,
            queries=args.queries,
            qrels=None if args.pooling else args.qrels,
            results_dir=results_dir,
        ),
        config,
        embedder=SentenceTransformerEmbedder(config.retrieval.embedding_model),
        reranker=CrossEncoderReranker(SentenceTransformerCrossEncoder(config.retrieval.cross_encoder_model)),
        query_sources=sources,
    )

    if args.pooling:
        report = payload["run_metadata"]["index_report"]
        print(f"pooling run complete: {report}")
    else:
        print(render(payload))
    print(f"elapsed: {time.monotonic() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
