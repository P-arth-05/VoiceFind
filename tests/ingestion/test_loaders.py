from pathlib import Path

from voicefind.ingestion.docx_loader import DocxLoader
from voicefind.ingestion.pdf_loader import PdfLoader
from voicefind.ingestion.pptx_loader import PptxLoader
from voicefind.ingestion.text_loader import TextLoader


def test_text_loader_reads_utf8(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("deadlock occurs when processes wait circularly", encoding="utf-8")

    result = TextLoader().load(path)

    assert "deadlock" in result.text
    assert result.page_count is None
    assert result.needs_ocr is False


def test_text_loader_survives_invalid_bytes(tmp_path: Path):
    path = tmp_path / "broken.txt"
    path.write_bytes(b"valid \xff\xfe invalid")

    result = TextLoader().load(path)

    assert "valid" in result.text


def test_pdf_loader_extracts_text_and_page_count(tmp_path: Path, make_pdf):
    path = make_pdf(
        tmp_path / "os_notes.pdf",
        ["Deadlock requires mutual exclusion and hold-and-wait conditions to occur.", "Page two body text here with enough characters."],
    )

    result = PdfLoader().load(path)

    assert "Deadlock" in result.text
    assert result.page_count == 2
    assert result.needs_ocr is False


def test_pdf_loader_flags_scanned_pdf_as_needs_ocr(tmp_path: Path, make_pdf):
    path = make_pdf(tmp_path / "scanned.pdf", ["", ""])

    result = PdfLoader().load(path)

    assert result.needs_ocr is True
    assert result.page_count == 2


def test_pdf_loader_threshold_is_configurable(tmp_path: Path, make_pdf):
    path = make_pdf(tmp_path / "sparse.pdf", ["short"])

    assert PdfLoader(min_chars_per_page=1).load(path).needs_ocr is False
    assert PdfLoader(min_chars_per_page=500).load(path).needs_ocr is True


def test_docx_loader_extracts_paragraphs(tmp_path: Path, make_docx):
    path = make_docx(tmp_path / "report.docx", ["Title line", "", "Body about scheduling"])

    result = DocxLoader().load(path)

    assert "Title line" in result.text
    assert "scheduling" in result.text
    assert result.page_count is None


def test_pptx_loader_extracts_slides_and_counts_them(tmp_path: Path, make_pptx):
    path = make_pptx(tmp_path / "lecture.pptx", ["Slide one on paging", "Slide two on TLBs"])

    result = PptxLoader().load(path)

    assert "paging" in result.text
    assert "TLBs" in result.text
    assert result.page_count == 2


def test_pdf_loader_reports_page_offsets(tmp_path: Path, make_pdf):
    path = make_pdf(tmp_path / "two_pages.pdf", ["First page body text.", "Second page body text."])

    result = PdfLoader().load(path)

    assert len(result.page_offsets) == 2
    assert result.page_offsets[0] == 0
    assert result.page_offsets[1] > 0
    assert "Second" in result.text[result.page_offsets[1] :]
    assert "Second" not in result.text[: result.page_offsets[1]]


def test_pptx_loader_reports_slide_offsets(tmp_path: Path, make_pptx):
    path = make_pptx(tmp_path / "deck.pptx", ["Slide one body", "Slide two body"])

    result = PptxLoader().load(path)

    assert len(result.page_offsets) == 2
    assert "two" in result.text[result.page_offsets[1] :]
    assert "two" not in result.text[: result.page_offsets[1]]


def test_pptx_offsets_stay_aligned_when_a_slide_is_empty(tmp_path: Path, make_pptx):
    path = make_pptx(tmp_path / "gappy.pptx", ["First slide", "", "Third slide"])

    result = PptxLoader().load(path)

    assert result.page_count == 3
    assert len(result.page_offsets) == 3
    assert "Third" in result.text[result.page_offsets[2] :]


def test_pageless_loaders_report_no_page_offsets(tmp_path: Path, make_docx):
    docx_path = make_docx(tmp_path / "doc.docx", ["text"])
    txt_path = tmp_path / "doc.txt"
    txt_path.write_text("text", encoding="utf-8")

    assert DocxLoader().load(docx_path).page_offsets == []
    assert TextLoader().load(txt_path).page_offsets == []


def test_loaders_do_not_modify_source_file(tmp_path: Path, make_docx):
    path = make_docx(tmp_path / "immutable.docx", ["content"])
    before = path.read_bytes()

    DocxLoader().load(path)

    assert path.read_bytes() == before
