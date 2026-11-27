from __future__ import annotations

from pathlib import Path

import pymupdf

from voicefind.ingestion.base import ExtractionResult, UnreadableDocumentError, join_pages

DEFAULT_MIN_CHARS_PER_PAGE = 32


class PdfLoader:
    """PyMuPDF text extraction. Scanned/image-only PDFs yield almost no extractable text; those
    are flagged needs_ocr rather than indexed as empty (ARCHITECTURE.md §11 — OCR itself is out
    of scope for v1)."""

    filetype = "pdf"

    def __init__(self, min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE) -> None:
        self.min_chars_per_page = min_chars_per_page

    def load(self, path: Path) -> ExtractionResult:
        pages: list[str] = []
        with pymupdf.open(path) as document:
            # Many published PDFs carry only an owner password (restricting printing/editing);
            # they open with an empty user password. One that needs a real password is skipped.
            if document.needs_pass and not document.authenticate(""):
                raise UnreadableDocumentError(f"{path.name} is password-protected")
            for page in document:
                pages.append(page.get_text())

        text, page_offsets = join_pages(pages)
        page_count = len(pages)
        needs_ocr = page_count > 0 and len(text.strip()) < self.min_chars_per_page * page_count
        return ExtractionResult(
            text=text,
            page_count=page_count,
            needs_ocr=needs_ocr,
            page_offsets=page_offsets,
        )
