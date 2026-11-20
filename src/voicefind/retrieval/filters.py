"""Optional post-retrieval metadata filters (ARCHITECTURE.md §6).

Applied to an over-fetched candidate pool rather than by partitioning the BM25/FAISS indexes:
at personal-corpus scale this is simpler and avoids rebuilding indexes per filter combination.

Filters run BEFORE aggregation (§7 step 5-6) and preserve the input ranking order. They do not
rewrite the `rank` field on the items they pass through — after filtering those ranks are no
longer contiguous, which is harmless because aggregation derives document ranks from input
*order*, not from that field (§8).

Evaluation discipline (§6): filters are disabled by default and must not be mixed into the four
primary ablation conditions; a filtered run is its own separately reported condition.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Protocol, TypeVar

from voicefind.common.types import Chunk, Document, QueryFilters, normalize_path

logger = logging.getLogger(__name__)

_GLOB_CHARACTERS = ("*", "?", "[")

RankedItem = TypeVar("RankedItem")


class MetadataResolver(Protocol):
    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]: ...

    def get_document(self, doc_id: str) -> Document | None: ...


class MetadataFilter:
    def __init__(self, resolver: MetadataResolver) -> None:
        self.resolver = resolver

    def apply(
        self,
        ranked_chunks: Sequence[RankedItem],
        filters: QueryFilters | None,
    ) -> list[RankedItem]:
        if filters is None or filters.is_empty() or not ranked_chunks:
            return list(ranked_chunks)

        chunk_ids = [item.chunk_id for item in ranked_chunks]  # type: ignore[attr-defined]
        chunks = {chunk.chunk_id: chunk for chunk in self.resolver.get_chunks(chunk_ids)}

        documents: dict[str, Document | None] = {}
        kept: list[RankedItem] = []

        for item in ranked_chunks:
            chunk = chunks.get(item.chunk_id)  # type: ignore[attr-defined]
            if chunk is None:
                logger.warning(
                    "Skipping unresolvable chunk_id %s during filtering",
                    item.chunk_id,  # type: ignore[attr-defined]
                )
                continue
            if chunk.doc_id not in documents:
                documents[chunk.doc_id] = self.resolver.get_document(chunk.doc_id)
            document = documents[chunk.doc_id]
            if document is not None and matches(document, filters):
                kept.append(item)

        return kept


def matches(document: Document, filters: QueryFilters) -> bool:
    """All supplied filters must pass (AND); unset filters are ignored."""
    if filters.file_type is not None:
        if document.filetype.lower() != filters.file_type.lower().lstrip("."):
            return False

    if filters.filename_pattern is not None:
        if not _filename_matches(document.path, filters.filename_pattern):
            return False

    if filters.folder_prefix is not None:
        folder = normalize_path(filters.folder_prefix)
        if not normalize_path(document.path).startswith(folder.rstrip("/") + "/"):
            return False

    if filters.modified_after is not None and document.mtime < filters.modified_after:
        return False

    if filters.modified_before is not None and document.mtime > filters.modified_before:
        return False

    return True


def _filename_matches(path: str, pattern: str) -> bool:
    name = Path(path).name.lower()
    lowered = pattern.lower()
    if any(character in pattern for character in _GLOB_CHARACTERS):
        return fnmatch(name, lowered)
    return lowered in name
