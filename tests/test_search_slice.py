"""M3's end-to-end searchable slice: scan -> load -> chunk -> store + index -> retrieve ->
resolve passages. This stands in for `pipeline/index_pipeline.py`, which is deferred until
there is more than one index to orchestrate (M4+).
"""

from pathlib import Path

from voicefind.chunking.sliding_window import SlidingWindowChunker
from voicefind.common.types import Document
from voicefind.indexing.bm25_index import BM25Index
from voicefind.indexing.store import ChunkStore
from voicefind.ingestion.scanner import scan
from voicefind.ingestion.text_loader import TextLoader
from voicefind.retrieval.bm25_retriever import BM25Retriever

OS_NOTES = (
    "Deadlock occurs when four conditions hold at once. "
    "Mutual exclusion and hold and wait are two of them. "
    "No preemption and circular wait complete the set."
)
NETWORK_NOTES = (
    "TCP provides reliable ordered delivery over IP. "
    "Congestion control uses a sliding window. "
    "Retransmission handles dropped segments."
)


def index_corpus(root: Path, store: ChunkStore) -> BM25Index:
    chunker = SlidingWindowChunker(chunk_size_words=12, chunk_overlap_words=3)
    loader = TextLoader()

    diff = scan([root], store.known_hashes())
    for scanned in diff.to_index:
        extraction = loader.load(Path(scanned.path))
        document = Document(
            doc_id=scanned.doc_id,
            path=scanned.path,
            filetype=scanned.filetype,
            content_hash=scanned.content_hash,
            mtime=scanned.mtime,
            page_count=extraction.page_count,
        )
        store.upsert_document(document)
        store.replace_chunks(
            document.doc_id,
            chunker.chunk(document, extraction.text, extraction.page_offsets),
        )
    for doc_id in diff.deleted:
        store.delete_document(doc_id)

    return BM25Index.build(store.iter_chunks())


def test_search_finds_the_right_document(tmp_path: Path):
    (tmp_path / "os.txt").write_text(OS_NOTES, encoding="utf-8")
    (tmp_path / "networks.txt").write_text(NETWORK_NOTES, encoding="utf-8")

    with ChunkStore() as store:
        index = index_corpus(tmp_path, store)
        results = BM25Retriever(index).retrieve("deadlock circular wait", k=5)

        assert results
        passages = store.get_chunks([result.chunk_id for result in results])
        top_document = store.get_document(passages[0].doc_id)
        assert Path(top_document.path).name == "os.txt"
        assert "deadlock" in passages[0].text.lower() or "circular" in passages[0].text.lower()


def test_retrieved_ids_all_resolve_to_stored_passages(tmp_path: Path):
    (tmp_path / "os.txt").write_text(OS_NOTES, encoding="utf-8")

    with ChunkStore() as store:
        index = index_corpus(tmp_path, store)
        results = BM25Retriever(index).retrieve("wait", k=10)

        passages = store.get_chunks([result.chunk_id for result in results])
        assert len(passages) == len(results)


def test_reindexing_unchanged_corpus_does_no_work(tmp_path: Path):
    (tmp_path / "os.txt").write_text(OS_NOTES, encoding="utf-8")

    with ChunkStore() as store:
        index_corpus(tmp_path, store)
        chunk_ids_before = {chunk.chunk_id for chunk in store.iter_chunks()}

        second_pass = scan([tmp_path], store.known_hashes())

        assert second_pass.to_index == []
        assert len(second_pass.unchanged) == 1
        assert {chunk.chunk_id for chunk in store.iter_chunks()} == chunk_ids_before


def test_edited_document_replaces_its_chunks_and_is_searchable(tmp_path: Path):
    source = tmp_path / "os.txt"
    source.write_text(OS_NOTES, encoding="utf-8")

    with ChunkStore() as store:
        index_corpus(tmp_path, store)
        old_chunk_ids = {chunk.chunk_id for chunk in store.iter_chunks()}

        source.write_text(
            "Semaphores and monitors are synchronization primitives for mutual exclusion.",
            encoding="utf-8",
        )
        index = index_corpus(tmp_path, store)

        new_chunk_ids = {chunk.chunk_id for chunk in store.iter_chunks()}
        assert new_chunk_ids.isdisjoint(old_chunk_ids)
        assert store.document_count() == 1

        retriever = BM25Retriever(index)
        assert retriever.retrieve("semaphores monitors", k=5)
        assert retriever.retrieve("deadlock circular", k=5) == []


def test_deleted_document_disappears_from_store_and_index(tmp_path: Path):
    (tmp_path / "os.txt").write_text(OS_NOTES, encoding="utf-8")
    (tmp_path / "networks.txt").write_text(NETWORK_NOTES, encoding="utf-8")

    with ChunkStore() as store:
        index_corpus(tmp_path, store)
        (tmp_path / "networks.txt").unlink()
        index = index_corpus(tmp_path, store)

        assert store.document_count() == 1
        assert BM25Retriever(index).retrieve("congestion control", k=5) == []
        assert BM25Retriever(index).retrieve("deadlock", k=5)


def test_index_survives_a_save_load_cycle(tmp_path: Path):
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    (corpus_root / "os.txt").write_text(OS_NOTES, encoding="utf-8")
    db_path = tmp_path / "store.sqlite3"
    index_path = tmp_path / "bm25.json"

    with ChunkStore(db_path) as store:
        index_corpus(corpus_root, store).save(index_path)

    with ChunkStore(db_path) as store:
        results = BM25Retriever(BM25Index.load(index_path)).retrieve("deadlock", k=5)

        assert results
        assert store.get_chunks([result.chunk_id for result in results])
