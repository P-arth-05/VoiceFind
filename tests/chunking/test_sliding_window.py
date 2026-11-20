import pytest

from voicefind.common.types import Document, compute_chunk_id
from voicefind.chunking.sliding_window import SlidingWindowChunker


def make_document(doc_id: str = "doc1", content_hash: str = "hash1") -> Document:
    return Document(
        doc_id=doc_id,
        path="/tmp/notes.txt",
        filetype="txt",
        content_hash=content_hash,
        mtime=1.0,
    )


def sentences(count: int, words_each: int = 10) -> str:
    return " ".join(
        " ".join(f"w{index}s{sentence}" for index in range(words_each)) + "."
        for sentence in range(count)
    )


def test_empty_text_yields_no_chunks():
    assert SlidingWindowChunker().chunk(make_document(), "") == []


def test_whitespace_only_text_yields_no_chunks():
    assert SlidingWindowChunker().chunk(make_document(), "   \n\n  \t ") == []


def test_short_text_is_a_single_chunk():
    chunks = SlidingWindowChunker().chunk(make_document(), "Deadlock needs circular wait.")

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Deadlock needs circular wait."
    assert chunks[0].start_offset == 0
    assert chunks[0].end_offset == len("Deadlock needs circular wait.")


def test_chunk_id_matches_architecture_formula():
    document = make_document()
    chunks = SlidingWindowChunker().chunk(document, "One sentence only.")

    assert chunks[0].chunk_id == compute_chunk_id(document.doc_id, document.content_hash, 0)


def test_chunk_ids_change_when_content_hash_changes():
    text = sentences(20)
    before = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=5).chunk(
        make_document(content_hash="old"), text
    )
    after = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=5).chunk(
        make_document(content_hash="new"), text
    )

    assert len(before) == len(after)
    assert {chunk.chunk_id for chunk in before}.isdisjoint(chunk.chunk_id for chunk in after)


def test_chunking_is_deterministic():
    text = sentences(30)
    chunker = SlidingWindowChunker(chunk_size_words=50, chunk_overlap_words=10)

    first = chunker.chunk(make_document(), text)
    second = chunker.chunk(make_document(), text)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [(c.start_offset, c.end_offset) for c in first] == [
        (c.start_offset, c.end_offset) for c in second
    ]


def test_long_text_splits_into_multiple_indexed_chunks():
    chunks = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=5).chunk(
        make_document(), sentences(20)
    )

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_offsets_match_chunk_text_exactly():
    text = sentences(25)
    chunks = SlidingWindowChunker(chunk_size_words=40, chunk_overlap_words=8).chunk(
        make_document(), text
    )

    for chunk in chunks:
        assert text[chunk.start_offset : chunk.end_offset] == chunk.text


def test_chunks_respect_size_budget_apart_from_overlap():
    chunker = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=5)

    for chunk in chunker.chunk(make_document(), sentences(20, words_each=7)):
        assert len(chunk.text.split()) <= 30


def test_consecutive_chunks_overlap():
    chunks = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=10).chunk(
        make_document(), sentences(20)
    )

    assert len(chunks) > 1
    for earlier, later in zip(chunks, chunks[1:]):
        assert later.start_offset < earlier.end_offset


def test_zero_overlap_produces_disjoint_chunks():
    chunks = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=0).chunk(
        make_document(), sentences(20)
    )

    assert len(chunks) > 1
    for earlier, later in zip(chunks, chunks[1:]):
        assert later.start_offset >= earlier.end_offset


def test_chunks_start_and_end_on_sentence_boundaries():
    text = sentences(20)
    chunks = SlidingWindowChunker(chunk_size_words=30, chunk_overlap_words=5).chunk(
        make_document(), text
    )

    for chunk in chunks:
        assert chunk.text == chunk.text.strip()
        assert chunk.text.endswith(".")


def test_sentence_longer_than_window_is_hard_split():
    text = " ".join(f"word{index}" for index in range(100)) + "."
    chunks = SlidingWindowChunker(chunk_size_words=20, chunk_overlap_words=5).chunk(
        make_document(), text
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text.split()) <= 20


def test_paragraph_breaks_are_treated_as_boundaries():
    text = "First paragraph text here\n\nSecond paragraph text here"
    chunks = SlidingWindowChunker(chunk_size_words=4, chunk_overlap_words=0).chunk(
        make_document(), text
    )

    assert any("First paragraph" in chunk.text for chunk in chunks)
    assert all("\n\n" not in chunk.text for chunk in chunks)


def test_page_numbers_assigned_from_page_offsets():
    page_one = "Alpha beta gamma delta."
    page_two = "Epsilon zeta eta theta."
    text = page_one + "\n" + page_two
    page_offsets = [0, len(page_one) + 1]

    chunks = SlidingWindowChunker(chunk_size_words=4, chunk_overlap_words=0).chunk(
        make_document(), text, page_offsets
    )

    assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_page_number_is_none_without_page_offsets():
    chunks = SlidingWindowChunker().chunk(make_document(), "Some text without pages.")

    assert chunks[0].page_number is None


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        SlidingWindowChunker(chunk_size_words=0)
    with pytest.raises(ValueError):
        SlidingWindowChunker(chunk_overlap_words=-1)
    with pytest.raises(ValueError):
        SlidingWindowChunker(chunk_size_words=10, chunk_overlap_words=10)


def test_all_words_are_covered_by_chunks():
    text = sentences(15, words_each=6)
    chunks = SlidingWindowChunker(chunk_size_words=20, chunk_overlap_words=4).chunk(
        make_document(), text
    )

    covered = set()
    for chunk in chunks:
        covered.update(chunk.text.split())

    assert covered == set(text.split())
