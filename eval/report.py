"""Result reporting (ARCHITECTURE.md §9, §10).

Reports the full condition x query-source matrix rather than a best cell: with 8 combinations on
a small query set, selecting the winner after the fact is exactly the multiple-comparisons trap
§10 warns about.

Bootstrap confidence intervals are added at M11.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.metrics import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    METRICS,
    bootstrap_ci,
    bootstrap_paired_delta_ci,
    per_query_values,
)


def load_results(path: str | Path) -> dict:
    target = Path(path)
    if target.is_dir():
        target = target / "results.json"
    return json.loads(target.read_text(encoding="utf-8"))


def format_matrix(payload: dict, metrics: tuple[str, ...] = METRICS) -> str:
    """Markdown table of every condition x query-source cell."""
    rows: list[list[str]] = []
    for result in payload["results"]:
        cells = [result["condition"], result["query_source"], str(result["queries_scored"])]
        cells.extend(f"{result['metrics'][metric]:.4f}" for metric in metrics)
        rows.append(cells)

    header = ["condition", "source", "n", *metrics]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def format_metadata(payload: dict) -> str:
    metadata: dict[str, Any] = payload["run_metadata"]
    config = metadata["config"]
    return "\n".join(
        [
            f"run:        {metadata['timestamp_utc']}",
            f"commit:     {metadata.get('git_commit') or 'unknown'}",
            f"python:     {metadata['python_version']}  ({metadata['platform']})",
            f"corpus:     {metadata['corpus']['document_count']} documents "
            f"({metadata['corpus']['root']})",
            f"chunks:     {metadata['index_report']['chunks']}",
            f"chunking:   {config['chunking']}",
            f"retrieval:  {config['retrieval']}",
        ]
    )


def confidence_intervals(payload: dict, metrics: tuple[str, ...] = METRICS) -> list[dict]:
    """Bootstrap CI per condition x source x metric, computed from the stored per-query values."""
    intervals: list[dict] = []
    for result in payload["results"]:
        per_query = result.get("per_query") or {}
        if not per_query:
            continue
        entry = {
            "condition": result["condition"],
            "query_source": result["query_source"],
            "metrics": {
                metric: bootstrap_ci(list(per_query_values(per_query, metric).values()))
                for metric in metrics
            },
        }
        intervals.append(entry)
    return intervals


def format_confidence_intervals(payload: dict, metrics: tuple[str, ...] = METRICS) -> str:
    intervals = confidence_intervals(payload, metrics)
    if not intervals:
        return ""

    header = ["condition", "source", *metrics]
    lines = [
        f"Bootstrap {int(BOOTSTRAP_CONFIDENCE * 100)}% CIs "
        f"({BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED})",
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for entry in intervals:
        cells = [entry["condition"], entry["query_source"]]
        for metric in metrics:
            ci = entry["metrics"][metric]
            cells.append(f"{ci['mean']:.3f} [{ci['lower']:.3f}, {ci['upper']:.3f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_source_deltas(payload: dict, metrics: tuple[str, ...] = METRICS) -> list[dict]:
    """Paired typed-vs-ASR deltas with CIs — the headline comparison, with its uncertainty."""
    from eval.run_ablation import QUERY_SOURCE_ASR, QUERY_SOURCE_TYPED

    by_key = {(r["condition"], r["query_source"]): r for r in payload["results"]}
    deltas: list[dict] = []

    for condition in sorted({condition for condition, _ in by_key}):
        typed = by_key.get((condition, QUERY_SOURCE_TYPED))
        asr = by_key.get((condition, QUERY_SOURCE_ASR))
        if not typed or not asr or not typed.get("per_query") or not asr.get("per_query"):
            continue
        deltas.append(
            {
                "condition": condition,
                "metrics": {
                    metric: bootstrap_paired_delta_ci(
                        per_query_values(typed["per_query"], metric),
                        per_query_values(asr["per_query"], metric),
                    )
                    for metric in metrics
                },
            }
        )
    return deltas


def format_paired_deltas(payload: dict, metrics: tuple[str, ...] = METRICS) -> str:
    deltas = paired_source_deltas(payload, metrics)
    if not deltas:
        return ""

    header = ["condition", *metrics]
    lines = [
        "Paired ASR - typed deltas (95% CI; * = interval excludes zero)",
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for entry in deltas:
        cells = [entry["condition"]]
        for metric in metrics:
            ci = entry["metrics"][metric]
            marker = "*" if ci.get("excludes_zero") else ""
            cells.append(f"{ci['mean']:+.3f} [{ci['lower']:+.3f}, {ci['upper']:+.3f}]{marker}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_asr_analysis(payload: dict) -> str:
    analysis = payload.get("asr_analysis")
    if not analysis:
        return ""

    aggregate = analysis["aggregate"]
    lines = [
        "ASR error analysis",
        f"  normalizer:       {aggregate['normalizer']}",
        f"  queries:          {aggregate['queries']}",
        f"  corpus WER:       {aggregate['corpus_wer']:.4f}",
        f"  mean query WER:   {aggregate['mean_query_wer']:.4f}",
        f"  exact match rate: {aggregate['exact_match_rate']:.4f}",
        f"  S/D/I:            {aggregate['substitutions']}/{aggregate['deletions']}"
        f"/{aggregate['insertions']}",
    ]
    return "\n".join(lines)


def format_source_comparison(payload: dict, metrics: tuple[str, ...] = METRICS) -> str:
    """Typed vs ASR per condition, with explicit deltas (§9)."""
    from eval.run_ablation import compare_sources

    comparisons = compare_sources(payload)
    if not comparisons:
        return ""

    header = ["condition", "source", *metrics]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for comparison in comparisons:
        for label in ("typed", "asr"):
            lines.append(
                "| "
                + " | ".join(
                    [comparison["condition"], label]
                    + [f"{comparison[label][metric]:.4f}" for metric in metrics]
                )
                + " |"
            )
        lines.append(
            "| "
            + " | ".join(
                [comparison["condition"], "delta"]
                + [f"{comparison['delta'][metric]:+.4f}" for metric in metrics]
            )
            + " |"
        )
    return "\n".join(lines)


def render(payload: dict) -> str:
    comparison = format_source_comparison(payload)
    sections = [
        format_metadata(payload),
        format_matrix(payload),
        format_confidence_intervals(payload),
        f"Typed vs ASR\n{comparison}" if comparison else "",
        format_paired_deltas(payload),
        format_asr_analysis(payload),
    ]
    return "\n\n".join(section for section in sections if section)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Render an ablation run's results")
    parser.add_argument("results", help="path to a results directory or results.json")
    args = parser.parse_args(argv)

    print(render(load_results(args.results)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
