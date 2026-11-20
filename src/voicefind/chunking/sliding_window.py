"""Sliding-window chunker (ARCHITECTURE.md §7 step 3, defaults in §16).

Size and overlap are measured in **whitespace-delimited words**, not model tokens: no tokenizer
is available at this milestone (sentence-transformers arrives at M4), and reporting a word count
as a token count would misstate an experimental parameter. The §16 target of ~300 tokens with
~15-20% overlap corresponds to roughly 220/40 words at the usual ~0.75 words-per-token ratio for
English prose.

Chunks are packed on sentence boundaries so passages don't start or end mid-sentence; a single
sentence longer than the window is hard-split by word count as a fallback.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence

from voicefind.common.types import Chunk, Document, compute_chunk_id

DEFAULT_CHUNK_SIZE_WORDS = 220
DEFAULT_CHUNK_OVERLAP_WORDS = 40

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_WORD = re.compile(r"\S+")


class SlidingWindowChunker:
    def __init__(
        self,
        chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
        chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
    ) -> None:
        if chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be positive")
        if chunk_overlap_words < 0:
            raise ValueError("chunk_overlap_words must not be negative")
        if chunk_overlap_words >= chunk_size_words:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")

        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words

    def chunk(
        self,
        document: Document,
        text: str,
        page_offsets: Sequence[int] | None = None,
    ) -> list[Chunk]:
        units = self._units(text)
        if not units:
            return []

        offsets = list(page_offsets or [])
        chunks: list[Chunk] = []
        start_unit = 0

        while start_unit < len(units):
            end_unit = start_unit
            words = 0
            while end_unit < len(units):
                next_words = words + units[end_unit][2]
                if end_unit > start_unit and next_words > self.chunk_size_words:
                    break
                words = next_words
                end_unit += 1

            start_offset = units[start_unit][0]
            end_offset = units[end_unit - 1][1]
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=compute_chunk_id(document.doc_id, document.content_hash, index),
                    doc_id=document.doc_id,
                    text=text[start_offset:end_offset],
                    chunk_index=index,
                    start_offset=start_offset,
                    end_offset=end_offset,
                    page_number=_page_for_offset(start_offset, offsets),
                )
            )

            if end_unit >= len(units):
                break
            start_unit = self._next_start(units, start_unit, end_unit)

        return chunks

    def _next_start(
        self, units: list[tuple[int, int, int]], start_unit: int, end_unit: int
    ) -> int:
        """Step back far enough to cover the overlap budget, but always make forward progress."""
        carried = 0
        candidate = end_unit
        while candidate > start_unit + 1 and carried < self.chunk_overlap_words:
            candidate -= 1
            carried += units[candidate][2]
        return max(candidate, start_unit + 1)

    def _units(self, text: str) -> list[tuple[int, int, int]]:
        """Sentence spans as (start_offset, end_offset, word_count), with oversized sentences
        hard-split so no unit exceeds the window."""
        units: list[tuple[int, int, int]] = []
        for start, end in _sentence_spans(text):
            words = [match.span() for match in _WORD.finditer(text, start, end)]
            if not words:
                continue
            if len(words) <= self.chunk_size_words:
                units.append((words[0][0], words[-1][1], len(words)))
                continue
            for position in range(0, len(words), self.chunk_size_words):
                group = words[position : position + self.chunk_size_words]
                units.append((group[0][0], group[-1][1], len(group)))
        return units


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(text):
        if boundary.start() > cursor:
            spans.append((cursor, boundary.start()))
        cursor = boundary.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return spans


def _page_for_offset(offset: int, page_offsets: Sequence[int]) -> int | None:
    if not page_offsets:
        return None
    return max(bisect_right(page_offsets, offset), 1)
