from pathlib import Path

import pytest

from eval.annotate import append_judgment, describe_document, load_existing, main
from eval.pooling import (
    DEFAULT_SHUFFLE_SEED,
    build_pool,
    missing_judgments,
    pool_coverage,
)


def payload_with(rankings: dict[tuple[str, str], dict[str, list[str]]]) -> dict:
    return {
        "results": [
            {"condition": condition, "query_source": source, "rankings": per_intent}
            for (condition, source), per_intent in rankings.items()
        ]
    }


SINGLE = payload_with({("bm25_only", "typed"): {"i1": ["docA", "docB"]}})

MULTI = payload_with(
    {
        ("bm25_only", "typed"): {"i1": ["docA", "docB"]},
        ("dense_only", "typed"): {"i1": ["docA", "docC"]},
        ("hybrid_rrf", "typed"): {"i1": ["docA"]},
        ("hybrid_rerank", "typed"): {"i1": ["docA"]},
        ("bm25_only", "asr"): {"i1": ["docA", "docD"]},
        ("dense_only", "asr"): {"i1": ["docE"]},
    }
)


def test_pool_from_one_run():
    pools = build_pool(SINGLE)

    assert {entry.doc_id for entry in pools["i1"]} == {"docA", "docB"}


def test_pool_is_the_union_across_conditions_and_sources():
    """§9: documents found only by one condition, or only via the spoken path, must be judged."""
    pools = build_pool(MULTI)

    assert {entry.doc_id for entry in pools["i1"]} == {
        "docA",
        "docB",
        "docC",
        "docD",
        "docE",
    }


def test_asr_only_document_is_included():
    pools = build_pool(MULTI)
    by_id = {entry.doc_id: entry for entry in pools["i1"]}

    assert by_id["docE"].found_by == {"dense_only/asr"}
    assert by_id["docD"].found_by == {"bm25_only/asr"}


def test_provenance_records_every_finder():
    pools = build_pool(MULTI)
    by_id = {entry.doc_id: entry for entry in pools["i1"]}

    # docA appears in 5 of the 6 runs; dense_only/asr returned only docE.
    assert len(by_id["docA"].found_by) == 5
    assert "dense_only/asr" not in by_id["docA"].found_by


def test_pool_respects_depth():
    deep = payload_with({("bm25_only", "typed"): {"i1": [f"doc{n}" for n in range(50)]}})

    pools = build_pool(deep, depth=3)

    assert len(pools["i1"]) == 3


def test_pool_order_is_shuffled_but_reproducible():
    """The judge's order must be stable so a reviewer can reconstruct what was shown."""
    deep = payload_with({("bm25_only", "typed"): {"i1": [f"doc{n:02d}" for n in range(20)]}})

    first = [entry.doc_id for entry in build_pool(deep, depth=20)["i1"]]
    second = [entry.doc_id for entry in build_pool(deep, depth=20)["i1"]]
    other_seed = [
        entry.doc_id for entry in build_pool(deep, depth=20, seed=DEFAULT_SHUFFLE_SEED + 1)["i1"]
    ]

    assert first == second
    assert first != sorted(first), "pool should not be presented in rank/id order"
    assert first != other_seed


def test_pool_handles_multiple_intents():
    multi = payload_with(
        {("bm25_only", "typed"): {"i1": ["docA"], "i2": ["docB"]}}
    )

    pools = build_pool(multi)

    assert set(pools) == {"i1", "i2"}


def test_empty_payload_gives_empty_pool():
    assert build_pool({"results": []}) == {}


def test_coverage_counts_single_run_discoveries():
    coverage = pool_coverage(build_pool(MULTI))

    assert coverage["intents"] == 1
    assert coverage["documents"] == 5
    # docB, docC, docD, docE were each found by exactly one condition/source.
    assert coverage["unique_to_one_run"] == 4


def test_coverage_of_empty_pool():
    assert pool_coverage({})["documents"] == 0


def test_missing_judgments_skips_already_judged():
    pools = build_pool(SINGLE)

    pending = missing_judgments(pools, {("i1", "docA")})

    assert [entry.doc_id for entry in pending] == ["docB"]


def test_load_existing_reads_qrels(tmp_path: Path):
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("i1\tdocA\t2\n# comment\ni2\tdocB\t0\n", encoding="utf-8")

    assert load_existing(qrels) == {("i1", "docA"), ("i2", "docB")}


def test_load_existing_tolerates_absent_file(tmp_path: Path):
    assert load_existing(tmp_path / "nope.tsv") == set()


def test_append_judgment_is_append_only(tmp_path: Path):
    """Appending, never rewriting: changing a label to improve a score must not be casual."""
    qrels = tmp_path / "qrels.tsv"
    append_judgment(qrels, "i1", "docA", 2)
    append_judgment(qrels, "i1", "docB", 0)

    lines = qrels.read_text(encoding="utf-8").strip().splitlines()
    assert lines == ["i1\tdocA\t2", "i1\tdocB\t0"]


def test_describe_document_without_a_store():
    assert "docA" in describe_document(None, "docA")


def test_describe_document_shows_name_and_text_but_no_provenance(tmp_path: Path):
    from voicefind.common.types import Chunk, Document
    from voicefind.indexing.store import ChunkStore

    with ChunkStore() as store:
        store.upsert_document(
            Document(
                doc_id="d1",
                path="/docs/os_notes.txt",
                filetype="txt",
                content_hash="h",
                mtime=1.0,
            )
        )
        store.replace_chunks(
            "d1",
            [
                Chunk(
                    chunk_id="c1",
                    doc_id="d1",
                    text="Deadlock requires circular wait.",
                    chunk_index=0,
                    start_offset=0,
                    end_offset=31,
                )
            ],
        )

        description = describe_document(store, "d1")

    assert "os_notes.txt" in description
    assert "Deadlock requires circular wait." in description
    for leak in ("bm25", "dense", "rank", "hybrid"):
        assert leak not in description.lower()


def test_describe_document_handles_stale_index():
    from voicefind.indexing.store import ChunkStore

    with ChunkStore() as store:
        assert "stale" in describe_document(store, "missing-doc")


def test_stats_only_mode_prints_coverage(tmp_path: Path, capsys):
    import json

    results_dir = tmp_path / "run"
    results_dir.mkdir()
    (results_dir / "results.json").write_text(json.dumps(MULTI), encoding="utf-8")
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"query_id": "q1", "intent_id": "i1", "typed_text": "deadlock"}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--results",
            str(results_dir),
            "--queries",
            str(queries),
            "--qrels",
            str(tmp_path / "qrels.tsv"),
            "--stats-only",
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "5 documents across 1 intents" in output
    assert "found by only one condition/source" in output


def test_eval_dataset_directory_holds_only_the_real_dataset_files():
    """Guard: test fixtures live in tmp_path, never in the real dataset directory
    (CLAUDE.md §2.4). Only the files the collection protocol produces may appear here."""
    allowed = {
        ".gitkeep",
        "README.md",
        "corpus_manifest.json",
        "queries.jsonl",
        "qrels.tsv",
        "audio",
    }
    dataset_dir = Path("eval/dataset")
    if not dataset_dir.exists():
        return
    for path in dataset_dir.iterdir():
        assert path.name in allowed, (
            f"unexpected file in eval/dataset: {path.name} — the real dataset must be "
            "human-authored, and nothing synthetic belongs here"
        )


def test_open_reprompts_and_never_records_a_grade(monkeypatch):
    """'o' opens the file and asks again; only a real grade is returned."""
    from eval import annotate

    answers = iter(["o", "o", "2"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    assert annotate._prompt_grade() == "open"
    assert annotate._prompt_grade() == "open"
    assert annotate._prompt_grade() == 2


def test_open_document_without_a_store_explains_instead_of_crashing(capsys):
    from eval.annotate import open_document

    open_document(None, "d1")

    assert "pass --store" in capsys.readouterr().out
