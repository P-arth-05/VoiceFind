from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from voicefind.ingestion.base import ExtractionResult, join_pages


class PptxLoader:
    """python-pptx shape text, slide by slide. page_count is the slide count, which is the
    natural page analogue for presentations."""

    filetype = "pptx"

    def load(self, path: Path) -> ExtractionResult:
        presentation = Presentation(str(path))
        slides: list[str] = []
        for slide in presentation.slides:
            parts = [
                shape.text_frame.text
                for shape in slide.shapes
                if shape.has_text_frame and shape.text_frame.text.strip()
            ]
            slides.append("\n".join(parts))

        text, page_offsets = join_pages(slides)
        return ExtractionResult(
            text=text,
            page_count=len(slides),
            page_offsets=page_offsets,
        )
