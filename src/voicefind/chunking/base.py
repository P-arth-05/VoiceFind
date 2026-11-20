"""Chunker protocol (ARCHITECTURE.md §4/§5). A chunker splits a document's extracted text into
overlapping `Chunk`s carrying character offsets and (where known) page numbers. It must not know
about BM25, FAISS, or embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from voicefind.common.types import Chunk, Document


class Chunker(Protocol):
    def chunk(
        self,
        document: Document,
        text: str,
        page_offsets: Sequence[int] | None = None,
    ) -> list[Chunk]: ...
