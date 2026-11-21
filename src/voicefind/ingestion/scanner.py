"""Filesystem scanner (ARCHITECTURE.md §7 step 1, §14). Walks configured roots read-only,
computes SHA-256 content hashes, captures mtime for date filtering, and diffs against
previously-seen hashes to drive incremental indexing.

Security invariants (§14): never writes to a scanned path; never follows a symlink that
resolves outside the configured roots; never logs file contents.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from voicefind.common.types import compute_content_hash, compute_doc_id, filetype_of

logger = logging.getLogger(__name__)


@dataclass
class ScannedFile:
    doc_id: str
    path: str
    filetype: str
    content_hash: str
    mtime: float


@dataclass
class ScanDiff:
    new: list[ScannedFile] = field(default_factory=list)
    changed: list[ScannedFile] = field(default_factory=list)
    unchanged: list[ScannedFile] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def to_index(self) -> list[ScannedFile]:
        return self.new + self.changed


def scan(
    roots: Iterable[str | Path],
    known_hashes: Mapping[str, str] | None = None,
) -> ScanDiff:
    """Walk `roots` and classify every supported file as new/changed/unchanged, plus report
    doc_ids in `known_hashes` that no longer exist on disk as deleted.

    `known_hashes` maps doc_id -> content_hash from the previous scan. It is injected rather
    than read from a store so ingestion stays independent of the indexing layer (§4).
    """
    known = dict(known_hashes or {})
    diff = ScanDiff()
    seen: set[str] = set()

    for file_path in _walk_supported_files(roots):
        if not is_indexable_document(file_path):
            continue
        filetype = filetype_of(file_path)

        doc_id = compute_doc_id(file_path)
        try:
            stat = file_path.stat()
            content_hash = compute_content_hash(file_path)
        except OSError as error:
            logger.warning("Skipping unreadable file %s: %s", doc_id, error.strerror)
            continue

        seen.add(doc_id)
        scanned = ScannedFile(
            doc_id=doc_id,
            path=str(file_path),
            filetype=filetype,
            content_hash=content_hash,
            mtime=stat.st_mtime,
        )

        previous = known.get(doc_id)
        if previous is None:
            diff.new.append(scanned)
        elif previous != content_hash:
            diff.changed.append(scanned)
        else:
            diff.unchanged.append(scanned)

    diff.deleted = [doc_id for doc_id in known if doc_id not in seen]
    return diff


_NON_DOCUMENT_PREFIXES = (
    "~$",  # Office lock file, present while a DOCX/PPTX is open; not a real document
    "._",  # macOS AppleDouble metadata, e.g. from unpacked zips
)


def is_indexable_document(path: str | Path) -> bool:
    """The single definition of "a corpus document", shared by the scanner and the evaluation
    manifest so that what is frozen is exactly what gets indexed."""
    name = Path(path).name
    return filetype_of(path) is not None and not name.startswith(_NON_DOCUMENT_PREFIXES)


def list_documents(root: str | Path) -> list[Path]:
    """Every indexable document under `root`, resolved and sorted."""
    return [path for path in _walk_supported_files([root]) if is_indexable_document(path)]


def _walk_supported_files(roots: Iterable[str | Path]) -> Iterable[Path]:
    for root in roots:
        root_path = Path(root).resolve()
        if not root_path.is_dir():
            logger.warning("Configured root is not a directory, skipping: %s", root_path)
            continue
        yield from _walk_root(root_path)


def _walk_root(root: Path) -> Iterable[Path]:
    for entry in sorted(root.rglob("*")):
        resolved = entry.resolve()
        if not _is_within(resolved, root):
            logger.warning("Refusing path resolving outside its root: %s", entry.name)
            continue
        if resolved.is_file():
            yield resolved


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents
