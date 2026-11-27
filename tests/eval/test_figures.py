import json
from pathlib import Path

import pytest

from eval.figures import FiguresError, generate

QRELS = "i1\tdocA\t2\ni2\tdocB\t1\ni3\tdocC\t1\n"

RANKINGS = {
    "typed": {"i1": ["docA", "x"], "i2": ["x", "docB"], "i3": ["docC"]},
    "asr": {"i1": ["x", "docA"], "i2": ["x", "y"], "i3": ["docC"]},
}


def write_run(tmp_path: Path, sources=("typed", "asr"), per_query_override=None) -> Path:
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text(QRELS, encoding="utf-8")
    results = []
    for condition in ("bm25_only", "hybrid_rerank"):
        for source in sources:
            entry = {
                "condition": condition,
                "query_source": source,
                "queries_scored": 3,
                "metrics": {},
                "rankings": RANKINGS[source],
            }
            if per_query_override:
                entry["per_query"] = per_query_override
            results.append(entry)
    payload = {
        "run_metadata": {
            "timestamp_utc": "2026-11-22T00:00:00+00:00",
            "git_commit": "abcdef1234567",
            "corpus": {"document_count": 5},
            "index_report": {"indexed": 5, "chunks": 9, "skipped_ocr": 0},
            "dataset": {"qrels": str(qrels)},
        },
        "results": results,
    }
    if "asr" in sources:
        payload["asr_analysis"] = {
            "aggregate": {"wer": 0.2},
            "per_query": {"i1": {"wer": 0.25}, "i2": {"wer": 0.5}, "i3": {"wer": 0.0}},
        }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_generates_every_table_and_figure_for_a_paired_run(tmp_path: Path):
    written = generate(write_run(tmp_path), tmp_path / "out", label=None)

    names = {path.name for path in written}
    assert {"primary.tex", "supplementary.tex", "ci.tex", "delta.tex", "macros.tex"} <= names
    assert {"primary_metrics.pdf", "set_metrics.pdf", "wer_vs_delta.pdf"} <= names
    assert all(path.stat().st_size > 0 for path in written)


def test_tables_carry_values_recomputed_from_rankings(tmp_path: Path):
    generate(write_run(tmp_path), tmp_path / "out", label=None)
    primary = (tmp_path / "out/tables/primary.tex").read_text(encoding="utf-8")

    # Typed: reciprocal ranks 1, 1/2, 1 -> MRR 0.833; spoken: 1/2, 0, 1 -> 0.500.
    assert "0.833" in primary and "0.500" in primary
    assert "abcdef1234567" in primary  # provenance header names the run


def test_typed_only_run_skips_paired_outputs(tmp_path: Path):
    written = generate(write_run(tmp_path, sources=("typed",)), tmp_path / "out", label=None)

    names = {path.name for path in written}
    assert "delta.tex" not in names and "wer_vs_delta.pdf" not in names


def test_pilot_label_is_stamped_on_every_caption(tmp_path: Path):
    generate(write_run(tmp_path), tmp_path / "out", label="pilot")

    for table in (tmp_path / "out/tables").glob("*.tex"):
        assert "PILOT RUN" in table.read_text(encoding="utf-8")


def test_macro_names_are_valid_latex_commands(tmp_path: Path):
    """LaTeX control words are letters only; a digit (e.g. from 'bm25') breaks compilation."""
    import re

    generate(write_run(tmp_path), tmp_path / "out", label=None)
    macros = (tmp_path / "out/macros.tex").read_text(encoding="utf-8")

    names = re.findall(r"\\newcommand\{\\([^}]*)\}", macros)
    assert names and all(name.isalpha() for name in names)


def test_mismatch_with_the_saved_run_is_an_error_not_a_silent_rewrite(tmp_path: Path):
    """If the qrels on disk no longer match the ones the run was scored with, stop."""
    wrong = {"i1": {"mrr": 0.0}, "i2": {"mrr": 0.0}, "i3": {"mrr": 0.0}}

    with pytest.raises(FiguresError, match="differs from the saved run"):
        generate(write_run(tmp_path, per_query_override=wrong), tmp_path / "out", label=None)


def test_prefix_namespaces_macros_and_labels_so_two_runs_can_coexist(tmp_path: Path):
    generate(write_run(tmp_path), tmp_path / "out", label="pilot", prefix="Pilot")

    macros = (tmp_path / "out/macros.tex").read_text(encoding="utf-8")
    primary = (tmp_path / "out/tables/primary.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\PilotRunQueries}" in macros
    assert r"\newcommand{\RunQueries}" not in macros
    assert r"\label{tab:pilot-primary}" in primary


def test_prefix_with_digits_is_rejected(tmp_path: Path):
    with pytest.raises(FiguresError, match="letters only"):
        generate(write_run(tmp_path), tmp_path / "out", label=None, prefix="Run2")
