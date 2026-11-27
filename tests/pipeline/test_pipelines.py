from pathlib import Path

import pytest

from voicefind.common.types import QueryFilters
from voicefind.indexing.store import ChunkStore
from voicefind.pipeline.index_pipeline import default_loaders, extract, index_corpus
from voicefind.pipeline.query_pipeline import Condition, PoolSizes, QueryPipeline
from voicefind.retrieval.reranker import CrossEncoderReranker

CORPUS = {
    "deadlock.txt": "Deadlock needs circular wait and mutual exclusion to occur at all.",
    "paging.txt": "Paging maps virtual pages to frames and raises a page fault on a miss.",
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    root.mkdir()
    for name, text in CORPUS.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def store():
    with ChunkStore() as handle:
        yield handle


def test_default_loaders_cover_the_v1_filetypes():
    assert set(default_loaders()) == {"pdf", "docx", "pptx", "txt"}


def test_index_corpus_indexes_and_reports(corpus: Path, store: ChunkStore):
    bundle, report = index_corpus([corpus], store)

    assert report.indexed == 2
    assert report.chunks > 0
    assert report.unchanged == 0
    assert len(bundle.bm25) == report.chunks
    assert bundle.dense is None


def test_index_corpus_is_incremental(corpus: Path, store: ChunkStore):
    index_corpus([corpus], store)

    _, second = index_corpus([corpus], store)

    assert second.indexed == 0
    assert second.unchanged == 2


def test_index_corpus_reindexes_an_edited_document(corpus: Path, store: ChunkStore):
    index_corpus([corpus], store)
    (corpus / "deadlock.txt").write_text("Semaphores guard critical sections.", encoding="utf-8")

    _, report = index_corpus([corpus], store)

    assert report.indexed == 1
    assert report.unchanged == 1


def test_index_corpus_handles_deletion(corpus: Path, store: ChunkStore):
    index_corpus([corpus], store)
    (corpus / "paging.txt").unlink()

    _, report = index_corpus([corpus], store)

    assert report.deleted == 1
    assert store.document_count() == 1


def test_index_corpus_builds_dense_index_when_embedder_given(corpus: Path, store: ChunkStore, embedder):
    bundle, report = index_corpus([corpus], store, embedder=embedder)

    assert bundle.dense is not None
    assert len(bundle.dense) == report.chunks


def test_scanned_pdf_is_recorded_but_not_chunked(tmp_path: Path, store: ChunkStore, make_pdf):
    root = tmp_path / "scans"
    root.mkdir()
    make_pdf(root / "scanned.pdf", ["", ""])

    _, report = index_corpus([root], store)

    assert report.skipped_ocr == 1
    assert report.chunks == 0
    assert store.get_document(next(iter(store.known_hashes()))).needs_ocr is True


def test_extract_helper(corpus: Path):
    result = extract(corpus / "deadlock.txt")

    assert "Deadlock" in result.text


def test_extract_rejects_unsupported_filetype(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")

    with pytest.raises(ValueError, match="No loader"):
        extract(path)


def pipeline_for(corpus: Path, store: ChunkStore, embedder=None, cross_encoder=None):
    bundle, _ = index_corpus([corpus], store, embedder=embedder)
    return QueryPipeline(
        bundle,
        embedder=embedder,
        reranker=CrossEncoderReranker(cross_encoder) if cross_encoder else None,
        pools=PoolSizes(retrieval=20, rerank=10, top_k=5),
    )


def test_available_conditions_without_models(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    assert pipeline.available_conditions() == [Condition.BM25_ONLY]


def test_available_conditions_with_everything(corpus: Path, store: ChunkStore, embedder, cross_encoder):
    pipeline = pipeline_for(corpus, store, embedder, cross_encoder)

    assert pipeline.available_conditions() == list(Condition)


def test_bm25_only_search_works_without_any_model(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    results = pipeline.search("deadlock circular wait", condition=Condition.BM25_ONLY)

    assert results
    assert Path(store.get_document(results[0].doc_id).path).name == "deadlock.txt"


def test_all_four_conditions_find_the_right_document(
    corpus: Path, store: ChunkStore, embedder, cross_encoder
):
    pipeline = pipeline_for(corpus, store, embedder, cross_encoder)

    for condition in Condition:
        results = pipeline.search("deadlock circular wait", condition=condition)
        assert results, condition
        assert Path(store.get_document(results[0].doc_id).path).name == "deadlock.txt"


def test_requesting_dense_without_embedder_raises(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    with pytest.raises(ValueError, match="needs dense retrieval"):
        pipeline.search("deadlock", condition=Condition.DENSE_ONLY)


def test_requesting_rerank_without_reranker_raises(corpus: Path, store: ChunkStore, embedder):
    pipeline = pipeline_for(corpus, store, embedder)

    with pytest.raises(ValueError, match="needs a reranker"):
        pipeline.search("deadlock", condition=Condition.HYBRID_RERANK)


def test_search_respects_k(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    assert len(pipeline.search("page fault deadlock wait", Condition.BM25_ONLY, k=1)) == 1


def test_default_condition_is_hybrid_rerank(corpus: Path, store: ChunkStore, embedder, cross_encoder):
    """§2: the live pipeline defaults to the full hybrid + reranking configuration."""
    pipeline = pipeline_for(corpus, store, embedder, cross_encoder)

    assert pipeline.search("deadlock", k=3) == pipeline.search(
        "deadlock", Condition.HYBRID_RERANK, k=3
    )


def test_blank_query_returns_nothing(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    assert pipeline.search("   ", condition=Condition.BM25_ONLY) == []


def test_filters_are_off_unless_passed(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    unfiltered = pipeline.search("page fault deadlock", condition=Condition.BM25_ONLY)
    filtered = pipeline.search(
        "page fault deadlock",
        condition=Condition.BM25_ONLY,
        filters=QueryFilters(filename_pattern="paging*"),
    )

    assert len(filtered) < len(unfiltered)
    assert Path(store.get_document(filtered[0].doc_id).path).name == "paging.txt"


def test_results_are_document_level_and_deduplicated(corpus: Path, store: ChunkStore):
    pipeline = pipeline_for(corpus, store)

    results = pipeline.search("wait page", condition=Condition.BM25_ONLY)

    doc_ids = [result.doc_id for result in results]
    assert len(doc_ids) == len(set(doc_ids))
    assert [result.rank for result in results] == list(range(1, len(results) + 1))


def _encrypted_pdf(path: Path, text: str, user_pw: str) -> None:
    import pymupdf

    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    document.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw=user_pw,
        permissions=pymupdf.PDF_PERM_ACCESSIBILITY,
    )
    document.close()


def test_password_protected_pdf_is_skipped_and_counted_not_fatal(tmp_path: Path, store: ChunkStore):
    """Regression: one password-protected PDF in a 1,000-file public dataset aborted indexing of
    the whole corpus with 'document closed or encrypted'."""
    root = tmp_path / "docs"
    root.mkdir()
    _encrypted_pdf(root / "locked.pdf", "secret deadlock notes " * 20, user_pw="needs-this")
    (root / "notes.txt").write_text("Deadlock requires circular wait. " * 10, encoding="utf-8")

    _, report = index_corpus([root], store)

    assert report.skipped_unreadable == 1
    assert report.indexed == 1
    assert report.chunks > 0


def test_owner_password_only_pdf_is_still_indexed(tmp_path: Path, store: ChunkStore):
    """PDFs restricted only by an owner password open with an empty user password."""
    root = tmp_path / "docs"
    root.mkdir()
    _encrypted_pdf(root / "restricted.pdf", "paging and page faults explained " * 20, user_pw="")

    _, report = index_corpus([root], store)

    assert report.skipped_unreadable == 0
    assert report.indexed == 1
    assert report.chunks > 0
