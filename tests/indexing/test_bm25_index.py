import json
from pathlib import Path

import pytest

from voicefind.common.types import Chunk
from voicefind.indexing.bm25_index import BM25Index, tokenize


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


@pytest.fixture
def index() -> BM25Index:
    return BM25Index.build(
        [
            make_chunk("c1", "Deadlock occurs when processes wait in a circular chain"),
            make_chunk("c2", "Paging translates virtual addresses using a page table"),
            make_chunk("c3", "Deadlock prevention requires breaking circular wait"),
        ]
    )


def test_tokenize_lowercases_and_splits_on_non_word():
    assert tokenize("Deadlock, PAGING; virtual-memory!") == [
        "deadlock",
        "paging",
        "virtual",
        "memory",
    ]


def test_build_indexes_every_chunk(index: BM25Index):
    assert len(index) == 3
    assert index.chunk_ids == ["c1", "c2", "c3"]


def test_search_ranks_relevant_chunks_first(index: BM25Index):
    results = index.search("deadlock circular wait", k=3)

    assert [chunk_id for chunk_id, _ in results] == ["c3", "c1"]


def test_search_respects_k(index: BM25Index):
    assert len(index.search("deadlock", k=1)) == 1


def test_search_excludes_chunks_without_query_term_overlap(index: BM25Index):
    results = index.search("paging", k=10)

    assert [chunk_id for chunk_id, _ in results] == ["c2"]


def test_single_document_corpus_still_matches():
    """Regression: BM25 IDF is negative when a term occurs in every document, so filtering on
    score > 0 used to drop a perfect match in a one-document index."""
    single = BM25Index.build([make_chunk("only", "Semaphores and monitors guard critical sections")])

    assert [chunk_id for chunk_id, _ in single.search("semaphores monitors", k=5)] == ["only"]


def test_term_present_in_every_chunk_is_still_retrievable():
    shared = BM25Index.build(
        [
            make_chunk("c1", "paging and segmentation"),
            make_chunk("c2", "paging and swapping"),
        ]
    )

    assert {chunk_id for chunk_id, _ in shared.search("paging", k=5)} == {"c1", "c2"}


def test_search_with_no_matching_terms_returns_empty(index: BM25Index):
    assert index.search("quantum entanglement", k=5) == []


def test_search_with_empty_query_returns_empty(index: BM25Index):
    assert index.search("", k=5) == []
    assert index.search("   !!! ", k=5) == []


def test_search_with_non_positive_k_returns_empty(index: BM25Index):
    assert index.search("deadlock", k=0) == []
    assert index.search("deadlock", k=-1) == []


def test_search_on_empty_index_returns_empty():
    assert BM25Index().search("anything", k=5) == []


def test_search_is_deterministic_for_tied_scores():
    tied = BM25Index.build(
        [make_chunk(f"c{n}", "identical text about paging") for n in range(5)]
    )

    first = tied.search("paging", k=5)
    second = tied.search("paging", k=5)

    assert first == second
    assert [chunk_id for chunk_id, _ in first] == sorted(chunk_id for chunk_id, _ in first)


def test_save_and_load_roundtrip(tmp_path: Path, index: BM25Index):
    path = tmp_path / "nested" / "bm25.json"
    index.save(path)

    loaded = BM25Index.load(path)

    assert loaded.chunk_ids == index.chunk_ids
    assert loaded.corpus == index.corpus
    assert loaded.search("deadlock circular", k=3) == index.search("deadlock circular", k=3)


def test_persisted_format_is_plain_json_without_pickle(tmp_path: Path, index: BM25Index):
    path = tmp_path / "bm25.json"
    index.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))

    assert set(payload) == {"format_version", "tokenizer", "chunk_ids", "corpus"}
    assert payload["tokenizer"] == "simple_lowercase_word_v1"
    assert payload["corpus"][0] == tokenize(
        "Deadlock occurs when processes wait in a circular chain"
    )


def test_index_does_not_persist_chunk_text(tmp_path: Path, index: BM25Index):
    path = tmp_path / "bm25.json"
    index.save(path)

    raw = path.read_text(encoding="utf-8")

    assert "Deadlock occurs when processes wait" not in raw


def test_load_rejects_unknown_format_version(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {"format_version": 99, "tokenizer": "simple_lowercase_word_v1", "chunk_ids": [], "corpus": []}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="format version"):
        BM25Index.load(path)


def test_load_rejects_tokenizer_mismatch(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {"format_version": 1, "tokenizer": "something_else", "chunk_ids": [], "corpus": []}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="tokenizer"):
        BM25Index.load(path)


def test_mismatched_ids_and_corpus_rejected():
    with pytest.raises(ValueError):
        BM25Index(chunk_ids=["c1", "c2"], corpus=[["only", "one"]])
