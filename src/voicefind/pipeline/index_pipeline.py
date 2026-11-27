"""Indexing orchestration: ingestion -> chunking -> indexing (ARCHITECTURE.md §3, §7).

Incremental by construction: the scanner diffs against hashes already in the store, so an
unchanged corpus does no work and an edited document has its stale chunks replaced (§7 step 5).

The dense index is optional so the BM25-only path (and anything running without embedding
models) stays usable — retrieval must never depend on components that aren't configured (§1).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from voicefind.chunking.sliding_window import SlidingWindowChunker
from voicefind.common.types import Chunk, Document
from voicefind.indexing.bm25_index import BM25Index
from voicefind.indexing.dense_index import DenseIndex
from voicefind.indexing.embedder import Embedder
from voicefind.indexing.store import ChunkStore
from voicefind.ingestion.base import DocumentLoader, ExtractionResult
from voicefind.ingestion.docx_loader import DocxLoader
from voicefind.ingestion.pdf_loader import PdfLoader
from voicefind.ingestion.pptx_loader import PptxLoader
from voicefind.ingestion.scanner import scan
from voicefind.ingestion.text_loader import TextLoader

logger = logging.getLogger(__name__)


def default_loaders(pdf_min_chars_per_page: int = 32) -> dict[str, DocumentLoader]:
    return {
        "pdf": PdfLoader(min_chars_per_page=pdf_min_chars_per_page),
        "docx": DocxLoader(),
        "pptx": PptxLoader(),
        "txt": TextLoader(),
    }


@dataclass
class IndexBundle:
    store: ChunkStore
    bm25: BM25Index
    dense: DenseIndex | None = None


@dataclass
class IndexReport:
    indexed: int = 0
    unchanged: int = 0
    deleted: int = 0
    skipped_ocr: int = 0
    # Supported type but unreadable (password-protected, corrupt). Not stored, so a later run
    # retries it if the file is fixed.
    skipped_unreadable: int = 0
    chunks: int = 0


def index_corpus(
    roots: Sequence[str | Path],
    store: ChunkStore,
    chunker: SlidingWindowChunker | None = None,
    loaders: dict[str, DocumentLoader] | None = None,
    embedder: Embedder | None = None,
) -> tuple[IndexBundle, IndexReport]:
    """Scan `roots`, (re)ingest whatever changed, and rebuild the retrieval indexes.

    The indexes are rebuilt wholesale from the store rather than mutated in place: neither
    rank-bm25 nor a FAISS flat index supports deletion, and at personal-corpus scale a rebuild
    is cheap and keeps the index provably consistent with the store (§7 step 5).
    """
    chunker = chunker or SlidingWindowChunker()
    loaders = loaders or default_loaders()
    report = IndexReport()

    diff = scan(roots, store.known_hashes())
    for scanned in diff.to_index:
        loader = loaders.get(scanned.filetype)
        if loader is None:
            logger.warning("No loader for filetype %s, skipping %s", scanned.filetype, scanned.doc_id)
            continue

        try:
            extraction = loader.load(Path(scanned.path))
        except Exception as error:  # noqa: BLE001 - one bad file must not abort the corpus
            # Not silent: logged with the reason and counted in the report. Content is never
            # logged, only the path and the error type (§14).
            logger.warning(
                "Skipping unreadable %s: %s: %s", scanned.path, type(error).__name__, error
            )
            report.skipped_unreadable += 1
            continue
        document = Document(
            doc_id=scanned.doc_id,
            path=scanned.path,
            filetype=scanned.filetype,
            content_hash=scanned.content_hash,
            mtime=scanned.mtime,
            page_count=extraction.page_count,
            needs_ocr=extraction.needs_ocr,
        )
        store.upsert_document(document)

        if extraction.needs_ocr:
            # Indexing empty text would make the document permanently unfindable while looking
            # successfully indexed; OCR is out of scope for v1 (§11).
            logger.warning("Skipping %s: text too sparse, needs OCR", scanned.path)
            store.replace_chunks(document.doc_id, [])
            report.skipped_ocr += 1
            continue

        chunks = chunker.chunk(document, extraction.text, extraction.page_offsets)
        store.replace_chunks(document.doc_id, chunks)
        report.indexed += 1

    for doc_id in diff.deleted:
        store.delete_document(doc_id)
        report.deleted += 1

    report.unchanged = len(diff.unchanged)

    chunks = list(store.iter_chunks())
    report.chunks = len(chunks)
    bundle = IndexBundle(
        store=store,
        bm25=BM25Index.build(chunks),
        dense=DenseIndex.build(chunks, embedder) if embedder is not None else None,
    )
    return bundle, report


def extract(path: str | Path, loaders: dict[str, DocumentLoader] | None = None) -> ExtractionResult:
    """Single-document extraction helper, for callers that need text without indexing."""
    loaders = loaders or default_loaders()
    suffix = Path(path).suffix.lower().lstrip(".")
    loader = loaders.get(suffix)
    if loader is None:
        raise ValueError(f"No loader registered for filetype {suffix!r}")
    return loader.load(Path(path))


def chunks_of(store: ChunkStore, doc_ids: Iterable[str]) -> list[Chunk]:
    wanted = set(doc_ids)
    return [chunk for chunk in store.iter_chunks() if chunk.doc_id in wanted]
