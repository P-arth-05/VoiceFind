"""DocumentLoader protocol (ARCHITECTURE.md §4/§5). A loader extracts raw text + structural
metadata from ONE file type. It must not chunk, embed, or interpret content, and must never
write to the file it reads (§14: originals are read-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class ExtractionResult:
    """What a loader returns. The identity fields of `Document` (doc_id, content_hash, mtime)
    come from the scanner instead, so loaders stay independent of change-detection concerns."""

    text: str
    page_count: int | None = None
    needs_ocr: bool = False
    page_offsets: list[int] = field(default_factory=list)
    """Character offset in `text` where each page/slide begins, ascending, one entry per page.
    Empty for formats with no pre-render page concept (txt, docx). The chunker uses this to
    attribute each chunk to a page (§5's Chunk.page_number); without it page_number stays None."""


class DocumentLoader(Protocol):
    filetype: str

    def load(self, path: Path) -> ExtractionResult: ...


def join_pages(pages: list[str], separator: str = "\n") -> tuple[str, list[int]]:
    """Concatenate per-page text and report where each page starts in the result. Empty pages
    are kept (as empty strings) so that offsets stay aligned with page numbers."""
    offsets: list[int] = []
    cursor = 0
    for index, page in enumerate(pages):
        offsets.append(cursor)
        cursor += len(page) + (len(separator) if index < len(pages) - 1 else 0)
    return separator.join(pages), offsets


class UnsupportedFiletypeError(ValueError):
    pass


class UnreadableDocumentError(ValueError):
    """The file exists and has a supported type but its content cannot be read (e.g. a PDF that
    requires a password, or a corrupt file). The indexer skips and counts these."""
