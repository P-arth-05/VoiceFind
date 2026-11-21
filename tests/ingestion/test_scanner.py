from pathlib import Path

import pytest

from voicefind.common.types import compute_doc_id
from voicefind.ingestion.scanner import _is_within, scan


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_scan_reports_new_files(tmp_path: Path):
    write(tmp_path / "a.txt", "alpha")
    write(tmp_path / "nested" / "b.txt", "beta")

    diff = scan([tmp_path])

    assert {Path(f.path).name for f in diff.new} == {"a.txt", "b.txt"}
    assert diff.changed == [] and diff.unchanged == [] and diff.deleted == []


def test_scan_skips_office_lock_and_macos_metadata_files(tmp_path: Path):
    """`~$x.docx` exists while a document is open in Office and would crash the DOCX loader;
    `._x.pdf` comes from unpacked macOS archives. Neither is a real document."""
    write(tmp_path / "real.txt", "real")
    (tmp_path / "~$report.docx").write_bytes(b"lock file")
    (tmp_path / "._notes.pdf").write_bytes(b"apple double")

    diff = scan([tmp_path])

    assert [Path(f.path).name for f in diff.new] == ["real.txt"]


def test_is_indexable_document_rules():
    from voicefind.ingestion.scanner import is_indexable_document

    assert is_indexable_document("notes.pdf")
    assert is_indexable_document("lecture.pptx")
    assert not is_indexable_document("~$lecture.pptx")
    assert not is_indexable_document("._notes.pdf")
    assert not is_indexable_document("lecture.ppt")
    assert not is_indexable_document("script.py")


def test_list_documents_matches_what_scan_indexes(tmp_path: Path):
    from voicefind.ingestion.scanner import list_documents

    write(tmp_path / "a.txt", "a")
    write(tmp_path / "sub" / "b.txt", "b")
    (tmp_path / "~$c.docx").write_bytes(b"lock")

    listed = {path.name for path in list_documents(tmp_path)}
    scanned = {Path(f.path).name for f in scan([tmp_path]).new}

    assert listed == scanned == {"a.txt", "b.txt"}


def test_scan_ignores_unsupported_filetypes(tmp_path: Path):
    write(tmp_path / "keep.txt", "keep")
    write(tmp_path / "skip.csv", "skip")
    write(tmp_path / "skip.md", "skip")

    diff = scan([tmp_path])

    assert [Path(f.path).name for f in diff.new] == ["keep.txt"]


def test_scan_detects_unchanged_and_changed_by_content_hash(tmp_path: Path):
    path = write(tmp_path / "doc.txt", "original")
    first = scan([tmp_path])
    known = {f.doc_id: f.content_hash for f in first.new}

    unchanged = scan([tmp_path], known)
    assert len(unchanged.unchanged) == 1
    assert unchanged.changed == [] and unchanged.new == []

    path.write_text("edited", encoding="utf-8")
    changed = scan([tmp_path], known)
    assert len(changed.changed) == 1
    assert changed.changed[0].doc_id == compute_doc_id(path)


def test_scan_reports_deleted_doc_ids(tmp_path: Path):
    path = write(tmp_path / "gone.txt", "temporary")
    first = scan([tmp_path])
    known = {f.doc_id: f.content_hash for f in first.new}

    path.unlink()
    diff = scan([tmp_path], known)

    assert diff.deleted == [compute_doc_id(path)]
    assert diff.new == [] and diff.changed == []


def test_mtime_is_captured(tmp_path: Path):
    path = write(tmp_path / "stamped.txt", "content")

    scanned = scan([tmp_path]).new[0]

    assert scanned.mtime == pytest.approx(path.stat().st_mtime)


def test_to_index_combines_new_and_changed(tmp_path: Path):
    write(tmp_path / "one.txt", "one")
    first = scan([tmp_path])
    known = {f.doc_id: f.content_hash for f in first.new}

    (tmp_path / "one.txt").write_text("one edited", encoding="utf-8")
    write(tmp_path / "two.txt", "two")
    diff = scan([tmp_path], known)

    assert len(diff.to_index) == 2


def test_scan_does_not_modify_scanned_files(tmp_path: Path):
    path = write(tmp_path / "readonly.txt", "untouched")
    before = (path.read_bytes(), path.stat().st_mtime)

    scan([tmp_path])

    assert (path.read_bytes(), path.stat().st_mtime) == before


def test_scan_skips_missing_root(tmp_path: Path):
    diff = scan([tmp_path / "nonexistent"])

    assert diff.new == [] and diff.deleted == []


def test_is_within_accepts_paths_under_root(tmp_path: Path):
    root = tmp_path / "root"
    assert _is_within(root, root)
    assert _is_within(root / "a.txt", root)
    assert _is_within(root / "nested" / "deep" / "a.txt", root)


def test_is_within_rejects_paths_outside_root(tmp_path: Path):
    root = tmp_path / "root"
    assert not _is_within(tmp_path / "outside" / "a.txt", root)
    assert not _is_within(tmp_path / "rootsibling" / "a.txt", root)
    assert not _is_within(tmp_path, root)


@pytest.mark.skipif(
    not hasattr(Path, "symlink_to"), reason="platform lacks symlink support"
)
def test_scan_refuses_symlink_escaping_the_root(tmp_path: Path):
    outside = tmp_path / "outside"
    root = tmp_path / "root"
    write(outside / "secret.txt", "should not be indexed")
    root.mkdir()
    write(root / "inside.txt", "fine")

    try:
        (root / "escape.txt").symlink_to(outside / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted in this environment")

    diff = scan([root])

    names = {Path(f.path).name for f in diff.new}
    assert names == {"inside.txt"}
