import json
from pathlib import Path

import pytest

from eval.dataset_io import (
    DatasetError,
    check_queries_are_judged,
    load_corpus_manifest,
    load_qrels,
    load_queries,
    write_corpus_manifest,
)
from voicefind.common.types import QueryRecord, RelevanceJudgment


def write_queries(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_load_queries_roundtrip(tmp_path: Path):
    path = write_queries(
        tmp_path / "queries.jsonl",
        [
            {"query_id": "q1", "intent_id": "i1", "typed_text": "deadlock notes"},
            {
                "query_id": "q2",
                "intent_id": "i2",
                "typed_text": "paging notes",
                "reference_transcript": "paging notes",
                "asr_transcript": "paging nodes",
                "asr_model": "small.en",
            },
        ],
    )

    queries = load_queries(path)

    assert [q.query_id for q in queries] == ["q1", "q2"]
    assert queries[0].asr_transcript is None
    assert queries[1].asr_transcript == "paging nodes"
    assert queries[1].reference_transcript == "paging notes"


def test_load_queries_requires_core_fields(tmp_path: Path):
    path = write_queries(tmp_path / "q.jsonl", [{"query_id": "q1", "intent_id": "i1"}])

    with pytest.raises(DatasetError, match="typed_text"):
        load_queries(path)


def test_load_queries_rejects_duplicate_ids(tmp_path: Path):
    path = write_queries(
        tmp_path / "q.jsonl",
        [
            {"query_id": "q1", "intent_id": "i1", "typed_text": "a"},
            {"query_id": "q1", "intent_id": "i2", "typed_text": "b"},
        ],
    )

    with pytest.raises(DatasetError, match="repeats query_id"):
        load_queries(path)


def test_load_queries_rejects_malformed_json(tmp_path: Path):
    path = tmp_path / "q.jsonl"
    path.write_text("{not json}", encoding="utf-8")

    with pytest.raises(DatasetError, match="not valid JSON"):
        load_queries(path)


def test_load_queries_rejects_empty_file(tmp_path: Path):
    path = tmp_path / "q.jsonl"
    path.write_text("\n# only a comment\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="No queries"):
        load_queries(path)


def test_load_queries_missing_file(tmp_path: Path):
    with pytest.raises(DatasetError, match="Missing queries file"):
        load_queries(tmp_path / "nope.jsonl")


def test_load_qrels_roundtrip(tmp_path: Path):
    path = tmp_path / "qrels.tsv"
    path.write_text("i1\tdocA\t2\ni1\tdocB\t0\ni2\tdocC\t1\n", encoding="utf-8")

    judgments = load_qrels(path)

    assert len(judgments) == 3
    assert judgments[0] == RelevanceJudgment(intent_id="i1", doc_id="docA", grade=2)


def test_load_qrels_rejects_wrong_field_count(tmp_path: Path):
    path = tmp_path / "qrels.tsv"
    path.write_text("i1\tdocA\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="expected"):
        load_qrels(path)


def test_load_qrels_rejects_non_integer_grade(tmp_path: Path):
    path = tmp_path / "qrels.tsv"
    path.write_text("i1\tdocA\tvery-relevant\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="not an integer"):
        load_qrels(path)


def test_load_qrels_rejects_duplicate_judgment(tmp_path: Path):
    path = tmp_path / "qrels.tsv"
    path.write_text("i1\tdocA\t1\ni1\tdocA\t2\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="repeats judgment"):
        load_qrels(path)


def test_check_queries_are_judged_detects_gaps():
    queries = [QueryRecord(query_id="q1", intent_id="i1", typed_text="x")]

    with pytest.raises(DatasetError, match="no relevance judgments"):
        check_queries_are_judged(queries, [RelevanceJudgment("other", "docA", 1)])


def test_check_queries_are_judged_passes_when_complete():
    queries = [QueryRecord(query_id="q1", intent_id="i1", typed_text="x")]

    check_queries_are_judged(queries, [RelevanceJudgment("i1", "docA", 1)])


def test_manifest_roundtrip_and_verify(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    (corpus / "b.txt").write_text("beta", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus, list(corpus.glob("*.txt")))
    manifest = load_corpus_manifest(manifest_path)

    assert set(manifest.documents) == {"a.txt", "b.txt"}
    manifest.verify(corpus)


def test_manifest_verify_detects_edited_document(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("original", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus, [corpus / "a.txt"])

    (corpus / "a.txt").write_text("edited", encoding="utf-8")

    with pytest.raises(DatasetError, match="hash mismatch"):
        load_corpus_manifest(manifest_path).verify(corpus)


def test_manifest_verify_detects_missing_document(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus, [corpus / "a.txt"])

    (corpus / "a.txt").unlink()

    with pytest.raises(DatasetError, match="missing"):
        load_corpus_manifest(manifest_path).verify(corpus)


def test_manifest_verify_detects_a_document_added_after_freezing(tmp_path: Path):
    """Evaluation indexes the whole root, so an unlisted document silently changes the corpus."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus)

    (corpus / "sub").mkdir()
    (corpus / "sub" / "late.txt").write_text("added later", encoding="utf-8")

    with pytest.raises(DatasetError, match="not in manifest: sub/late.txt"):
        load_corpus_manifest(manifest_path).verify(corpus)


def test_manifest_ignores_non_documents_added_after_freezing(tmp_path: Path):
    """Lock files, macOS metadata and unsupported types are never indexed, so they must not
    invalidate a frozen corpus."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.docx").write_bytes(b"pretend docx")
    manifest_path = tmp_path / "manifest.json"
    write_corpus_manifest(manifest_path, corpus)

    (corpus / "~$a.docx").write_bytes(b"lock")
    (corpus / "._a.pdf").write_bytes(b"apple double")
    (corpus / "notes.md").write_text("unsupported type", encoding="utf-8")

    load_corpus_manifest(manifest_path).verify(corpus)


def test_write_manifest_without_paths_freezes_every_document(tmp_path: Path):
    corpus = tmp_path / "corpus"
    (corpus / "nested").mkdir(parents=True)
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    (corpus / "nested" / "b.pdf").write_bytes(b"%PDF fake")
    (corpus / "~$b.pptx").write_bytes(b"lock")
    (corpus / "script.py").write_text("print()", encoding="utf-8")

    manifest = write_corpus_manifest(tmp_path / "m.json", corpus)

    assert set(manifest.documents) == {"a.txt", "nested/b.pdf"}


def test_write_manifest_filters_non_documents_from_explicit_paths(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    (corpus / "~$a.docx").write_bytes(b"lock")
    (corpus / "image.jpg").write_bytes(b"jpg")

    manifest = write_corpus_manifest(tmp_path / "m.json", corpus, list(corpus.rglob("*")))

    assert set(manifest.documents) == {"a.txt"}


def test_manifest_rejects_empty_document_set(tmp_path: Path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"root": ".", "documents": {}}), encoding="utf-8")

    with pytest.raises(DatasetError, match="no documents"):
        load_corpus_manifest(path)
