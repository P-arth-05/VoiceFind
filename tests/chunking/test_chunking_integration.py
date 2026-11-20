"""Loader -> chunker integration: page attribution must survive the hand-off (ARCHITECTURE.md
§7 steps 2-3). Unit tests cover each side separately; this checks they agree."""

from pathlib import Path

from voicefind.chunking.sliding_window import SlidingWindowChunker
from voicefind.common.types import Document, compute_content_hash, compute_doc_id
from voicefind.ingestion.pdf_loader import PdfLoader
from voicefind.ingestion.scanner import scan


def test_pdf_chunks_carry_correct_page_numbers(tmp_path: Path, make_pdf):
    path = make_pdf(
        tmp_path / "os_notes.pdf",
        [
            "Deadlock arises when four conditions hold simultaneously in a system.",
            "Banker algorithm avoids unsafe states by simulating allocation requests.",
        ],
    )
    extraction = PdfLoader().load(path)
    document = Document(
        doc_id=compute_doc_id(path),
        path=str(path),
        filetype="pdf",
        content_hash=compute_content_hash(path),
        mtime=path.stat().st_mtime,
        page_count=extraction.page_count,
    )

    chunks = SlidingWindowChunker(chunk_size_words=8, chunk_overlap_words=0).chunk(
        document, extraction.text, extraction.page_offsets
    )

    assert len(chunks) > 1
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    for chunk in chunks:
        if "Deadlock" in chunk.text:
            assert chunk.page_number == 1
        if "Banker" in chunk.text:
            assert chunk.page_number == 2


def test_scanner_output_feeds_document_and_chunker(tmp_path: Path):
    source = tmp_path / "notes.txt"
    source.write_text(
        "Virtual memory uses paging. Page faults trap into the kernel. The TLB caches entries.",
        encoding="utf-8",
    )

    scanned = scan([tmp_path]).new[0]
    document = Document(
        doc_id=scanned.doc_id,
        path=scanned.path,
        filetype=scanned.filetype,
        content_hash=scanned.content_hash,
        mtime=scanned.mtime,
    )
    text = source.read_text(encoding="utf-8")

    chunks = SlidingWindowChunker(chunk_size_words=6, chunk_overlap_words=2).chunk(
        document, text
    )

    assert len(chunks) > 1
    assert all(chunk.doc_id == scanned.doc_id for chunk in chunks)
    for chunk in chunks:
        assert text[chunk.start_offset : chunk.end_offset] == chunk.text
