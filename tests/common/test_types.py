import hashlib
from pathlib import Path

from voicefind.common.types import (
    Document,
    compute_content_hash,
    compute_doc_id,
    filetype_of,
    normalize_path,
)


def test_doc_id_is_stable_for_same_path(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("a", encoding="utf-8")

    assert compute_doc_id(path) == compute_doc_id(path)


def test_doc_id_follows_path_not_content(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("original", encoding="utf-8")
    before = compute_doc_id(path)

    path.write_text("edited", encoding="utf-8")

    assert compute_doc_id(path) == before


def test_doc_id_differs_across_paths(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("x", encoding="utf-8")
    b.write_text("x", encoding="utf-8")

    assert compute_doc_id(a) != compute_doc_id(b)


def test_doc_id_insensitive_to_path_spelling(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("x", encoding="utf-8")
    indirect = tmp_path / "." / "notes.txt"

    assert compute_doc_id(indirect) == compute_doc_id(path)


def test_normalize_path_is_absolute_posix(tmp_path: Path):
    path = tmp_path / "f.txt"
    path.write_text("x", encoding="utf-8")

    normalized = normalize_path(path)

    assert "\\" not in normalized
    assert normalized.endswith("f.txt")


def test_content_hash_is_sha256_of_bytes(tmp_path: Path):
    path = tmp_path / "f.txt"
    payload = b"deadlock notes"
    path.write_bytes(payload)

    assert compute_content_hash(path) == hashlib.sha256(payload).hexdigest()


def test_content_hash_changes_with_content(tmp_path: Path):
    path = tmp_path / "f.txt"
    path.write_text("before", encoding="utf-8")
    before = compute_content_hash(path)

    path.write_text("after", encoding="utf-8")

    assert compute_content_hash(path) != before


def test_filetype_of_supported_and_unsupported():
    assert filetype_of("a.pdf") == "pdf"
    assert filetype_of("a.DOCX") == "docx"
    assert filetype_of("a.pptx") == "pptx"
    assert filetype_of("a.txt") == "txt"
    assert filetype_of("a.csv") is None
    assert filetype_of("a") is None


def test_document_defaults():
    document = Document(
        doc_id="d", path="/tmp/a.txt", filetype="txt", content_hash="h", mtime=1.0
    )

    assert document.page_count is None
    assert document.needs_ocr is False
