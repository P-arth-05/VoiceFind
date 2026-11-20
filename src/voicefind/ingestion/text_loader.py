from __future__ import annotations

from pathlib import Path

from voicefind.ingestion.base import ExtractionResult


class TextLoader:
    filetype = "txt"

    def load(self, path: Path) -> ExtractionResult:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return ExtractionResult(text=text, page_count=None)
