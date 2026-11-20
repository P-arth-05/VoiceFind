from __future__ import annotations

from pathlib import Path

import docx

from voicefind.ingestion.base import ExtractionResult


class DocxLoader:
    """python-docx paragraph + table text. DOCX has no page concept until rendered, so
    page_count stays None rather than being guessed."""

    filetype = "docx"

    def load(self, path: Path) -> ExtractionResult:
        document = docx.Document(str(path))
        blocks = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                blocks.extend(cell.text for cell in row.cells)
        text = "\n".join(block for block in blocks if block.strip())
        return ExtractionResult(text=text, page_count=None)
