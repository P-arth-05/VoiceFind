"""Ranking stability under ASR: how much does each condition's ranking change when the typed
query is replaced by its Whisper transcript? (ARCHITECTURE.md §9.)

Needs no relevance judgments: it compares the typed and spoken rankings of the same intent
directly, so it can be measured on the pooling run. It answers "does the spoken query return the
same documents?", not "are they relevant?"; a ranking can change without losing quality.

Writes `<out>/tables/stability.tex` and `<out>/stability_macros.tex`.

Usage:
    python -m eval.stability results/pooling/<run> --queries eval/dataset/queries.jsonl --out report/generated-stability
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from eval.asr_metrics import word_error_rate
from eval.dataset_io import load_queries
from eval.figures import CONDITION_LABELS, CONDITION_MACROS, CONDITION_ORDER, provenance
from eval.report import load_results

DEPTH = 10


def overlap(a: Sequence[str], b: Sequence[str], depth: int = DEPTH) -> float:
    """Shared documents in the two top-k lists, as a fraction of k."""
    return len(set(a[:depth]) & set(b[:depth])) / depth


def stability(payload: dict, erroneous: set[str]) -> dict[str, dict[str, float]]:
    by_key = {(r["condition"], r["query_source"]): r["rankings"] for r in payload["results"]}
    out: dict[str, dict[str, float]] = {}
    for condition in CONDITION_ORDER:
        typed, spoken = by_key.get((condition, "typed")), by_key.get((condition, "asr"))
        if typed is None or spoken is None:
            continue
        intents = sorted(set(typed) & set(spoken))
        errs = [i for i in intents if i in erroneous]
        out[condition] = {
            "queries": len(intents),
            "identical": sum(typed[i][:DEPTH] == spoken[i][:DEPTH] for i in intents) / len(intents),
            "top1": sum(typed[i][:1] == spoken[i][:1] for i in intents) / len(intents),
            "overlap": sum(overlap(typed[i], spoken[i]) for i in intents) / len(intents),
            "err_queries": len(errs),
            "err_overlap": (sum(overlap(typed[i], spoken[i]) for i in errs) / len(errs)) if errs else float("nan"),
            "err_top1": (sum(typed[i][:1] == spoken[i][:1] for i in errs) / len(errs)) if errs else float("nan"),
        }
    return out


def erroneous_intents(queries_path: Path) -> set[str]:
    return {
        q.intent_id
        for q in load_queries(queries_path)
        if q.asr_transcript is not None
        and q.reference_transcript
        and word_error_rate(q.reference_transcript, q.asr_transcript).errors > 0
    }


def table(stats: dict[str, dict[str, float]]) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.0f}\\%"

    n_err = next(iter(stats.values()))["err_queries"]
    lines = [
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\caption{Ranking stability when the typed query is replaced by its Whisper transcript, "
        f"over all intents and over the {n_err} intents whose transcript contains an error. "
        "Identical: same top-10 in the same order. Top-1: same first result. Overlap: mean share "
        "of top-10 documents in common. Measured without relevance judgments.}",
        "\\label{tab:stability}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{All intents} & \\multicolumn{2}{c}{Intents with an ASR error} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        "Condition & Identical & Top-1 & Overlap@10 & Top-1 & Overlap@10 \\\\",
        "\\midrule",
    ]
    for condition, s in stats.items():
        lines.append(
            f"{CONDITION_LABELS[condition]} & {pct(s['identical'])} & {pct(s['top1'])} & "
            f"{pct(s['overlap'])} & {pct(s['err_top1'])} & {pct(s['err_overlap'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def macros(stats: dict[str, dict[str, float]]) -> str:
    lines = []
    for condition, s in stats.items():
        name = CONDITION_MACROS[condition]
        for key, macro in (("identical", "Identical"), ("top1", "TopOne"), ("overlap", "Overlap"),
                           ("err_overlap", "ErrOverlap"), ("err_top1", "ErrTopOne")):
            lines.append(f"\\newcommand{{\\Stab{name}{macro}}}{{{100 * s[key]:.0f}\\%}}")
    first = next(iter(stats.values()))
    lines.append(f"\\newcommand{{\\StabErrQueries}}{{{first['err_queries']}}}")
    lines.append(f"\\newcommand{{\\StabQueries}}{{{first['queries']}}}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--queries", type=Path, default=Path("eval/dataset/queries.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("report/generated-stability"))
    args = parser.parse_args(argv)

    payload = load_results(args.results)
    stats = stability(payload, erroneous_intents(args.queries))
    header = provenance(payload, None)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "tables/stability.tex").write_text(header + table(stats), encoding="utf-8")
    (args.out / "stability_macros.tex").write_text(header + macros(stats), encoding="utf-8")
    for condition, s in stats.items():
        print(condition, {k: round(v, 3) for k, v in s.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
