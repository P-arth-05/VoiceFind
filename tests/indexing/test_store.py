from pathlib import Path

from voicefind.common.types import Chunk, Document
from voicefind.indexing.store import ChunkStore


def make_document(doc_id: str = "doc1", content_hash: str = "hash1") -> Document:
    return Document(
        doc_id=doc_id,
        path=f"/docs/{doc_id}.txt",
        filetype="txt",
        content_hash=content_hash,
        mtime=123.0,
        page_count=2,
    )


def make_chunk(doc_id: str, index: int, text: str = "body") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}-c{index}",
        doc_id=doc_id,
        text=text,
        chunk_index=index,
        start_offset=index * 10,
        end_offset=index * 10 + len(text),
        page_number=1,
    )


def test_roundtrip_document():
    with ChunkStore() as store:
        document = make_document()
        store.upsert_document(document)

        assert store.get_document("doc1") == document
        assert store.document_count() == 1


def test_upsert_document_updates_in_place():
    with ChunkStore() as store:
        store.upsert_document(make_document(content_hash="old"))
        store.upsert_document(make_document(content_hash="new"))

        assert store.document_count() == 1
        assert store.get_document("doc1").content_hash == "new"


def test_get_document_returns_none_when_absent():
    with ChunkStore() as store:
        assert store.get_document("missing") is None


def test_roundtrip_chunks():
    with ChunkStore() as store:
        store.upsert_document(make_document())
        chunks = [make_chunk("doc1", 0, "alpha"), make_chunk("doc1", 1, "beta")]
        store.replace_chunks("doc1", chunks)

        assert store.chunk_count() == 2
        assert store.get_chunk("doc1-c0") == chunks[0]


def test_replace_chunks_removes_previous_rows():
    with ChunkStore() as store:
        store.upsert_document(make_document())
        store.replace_chunks("doc1", [make_chunk("doc1", 0), make_chunk("doc1", 1)])

        store.replace_chunks("doc1", [make_chunk("doc1", 0, "rewritten")])

        assert store.chunk_count() == 1
        assert store.get_chunk("doc1-c0").text == "rewritten"
        assert store.get_chunk("doc1-c1") is None


def test_get_chunks_preserves_requested_order():
    with ChunkStore() as store:
        store.upsert_document(make_document())
        store.replace_chunks(
            "doc1", [make_chunk("doc1", index) for index in range(3)]
        )

        requested = ["doc1-c2", "doc1-c0", "doc1-c1"]
        assert [chunk.chunk_id for chunk in store.get_chunks(requested)] == requested


def test_get_chunks_skips_unknown_ids():
    with ChunkStore() as store:
        store.upsert_document(make_document())
        store.replace_chunks("doc1", [make_chunk("doc1", 0)])

        found = store.get_chunks(["missing", "doc1-c0"])

        assert [chunk.chunk_id for chunk in found] == ["doc1-c0"]


def test_get_chunks_with_empty_input():
    with ChunkStore() as store:
        assert store.get_chunks([]) == []


def test_delete_document_cascades_to_chunks():
    with ChunkStore() as store:
        store.upsert_document(make_document())
        store.replace_chunks("doc1", [make_chunk("doc1", 0)])

        store.delete_document("doc1")

        assert store.document_count() == 0
        assert store.chunk_count() == 0


def test_known_hashes_feeds_scanner_change_detection():
    with ChunkStore() as store:
        store.upsert_document(make_document("doc1", "hash1"))
        store.upsert_document(make_document("doc2", "hash2"))

        assert store.known_hashes() == {"doc1": "hash1", "doc2": "hash2"}


def test_iter_chunks_is_ordered_by_document_then_index():
    with ChunkStore() as store:
        store.upsert_document(make_document("docA"))
        store.upsert_document(make_document("docB"))
        store.replace_chunks("docB", [make_chunk("docB", 1), make_chunk("docB", 0)])
        store.replace_chunks("docA", [make_chunk("docA", 0)])

        ordered = [chunk.chunk_id for chunk in store.iter_chunks()]

        assert ordered == ["docA-c0", "docB-c0", "docB-c1"]


def test_store_persists_to_disk(tmp_path: Path):
    db_path = tmp_path / "nested" / "store.sqlite3"

    with ChunkStore(db_path) as store:
        store.upsert_document(make_document())
        store.replace_chunks("doc1", [make_chunk("doc1", 0, "persisted")])

    with ChunkStore(db_path) as reopened:
        assert reopened.get_chunk("doc1-c0").text == "persisted"
        assert reopened.known_hashes() == {"doc1": "hash1"}


def test_chunks_for_document_returns_only_that_document_in_order():
    with ChunkStore() as store:
        for doc_id in ("doc1", "doc2"):
            store.upsert_document(make_document(doc_id))
        store.replace_chunks("doc1", [make_chunk("doc1", 1, "second"), make_chunk("doc1", 0, "first")])
        store.replace_chunks("doc2", [make_chunk("doc2", 0, "other")])

        chunks = store.chunks_for_document("doc1")

    assert [chunk.text for chunk in chunks] == ["first", "second"]


def test_chunks_for_unknown_document_is_empty():
    with ChunkStore() as store:
        assert store.chunks_for_document("nope") == []
