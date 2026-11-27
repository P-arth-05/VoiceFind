"""sqlite metadata store (ARCHITECTURE.md §4, §16). Maps chunk_id/doc_id to text, path, mtime
and offsets. The BM25 and FAISS indexes hold only ids, so this is the single place chunk text
and document metadata live.

It also supplies the previously-seen content hashes that the scanner diffs against (§7 step 1),
which is what makes indexing incremental.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from voicefind.common.types import Chunk, Document

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    path         TEXT NOT NULL,
    filetype     TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    mtime        REAL NOT NULL,
    page_count   INTEGER,
    needs_ocr    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    text         TEXT NOT NULL,
    chunk_index  INTEGER NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset   INTEGER NOT NULL,
    page_number  INTEGER
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
"""


class ChunkStore:
    """One connection guarded by a lock.

    `check_same_thread=False` is required because the API serves sync endpoints from a
    threadpool, so requests touch the store from threads other than the one that opened it.
    Thread-local connections would be the usual alternative, but they break `:memory:` (each
    thread would get its own empty database). At single-user scale, serializing access costs
    nothing.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    def __enter__(self) -> ChunkStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def upsert_document(self, document: Document) -> None:
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO documents
                    (doc_id, path, filetype, content_hash, mtime, page_count, needs_ocr)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    path = excluded.path,
                    filetype = excluded.filetype,
                    content_hash = excluded.content_hash,
                    mtime = excluded.mtime,
                    page_count = excluded.page_count,
                    needs_ocr = excluded.needs_ocr
                """,
                (
                    document.doc_id,
                    document.path,
                    document.filetype,
                    document.content_hash,
                    document.mtime,
                    document.page_count,
                    int(document.needs_ocr),
                ),
            )
            self._connection.commit()

    def get_document(self, doc_id: str) -> Document | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return _document_from_row(row) if row else None

    def replace_chunks(self, doc_id: str, chunks: Iterable[Chunk]) -> None:
        """Delete this document's existing chunks, then insert the given ones. Chunk ids embed
        the content hash (§5), so a re-chunked document never silently keeps stale rows."""
        with self._lock:
            self._do_replace_chunks(doc_id, chunks)

    def _do_replace_chunks(self, doc_id: str, chunks: Iterable[Chunk]) -> None:
        self._connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._connection.executemany(
            """
            INSERT INTO chunks
                (chunk_id, doc_id, text, chunk_index, start_offset, end_offset, page_number)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.text,
                    chunk.chunk_index,
                    chunk.start_offset,
                    chunk.end_offset,
                    chunk.page_number,
                )
                for chunk in chunks
            ],
        )
        self._connection.commit()

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        return _chunk_from_row(row) if row else None

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Fetch chunks preserving the order of `chunk_ids`, which is a ranking order at call
        sites. Unknown ids are skipped rather than raising."""
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", tuple(chunk_ids)
            ).fetchall()
        by_id = {row["chunk_id"]: _chunk_from_row(row) for row in rows}
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    def chunks_for_document(self, doc_id: str) -> list[Chunk]:
        """One document's chunks in reading order, without scanning the whole corpus."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
            ).fetchall()
        return [_chunk_from_row(row) for row in rows]

    def iter_chunks(self) -> Iterator[Chunk]:
        # Materialized under the lock rather than streamed: a lazy cursor would hold the
        # connection across the caller's loop, which other threads also need.
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM chunks ORDER BY doc_id, chunk_index"
            ).fetchall()
        return iter([_chunk_from_row(row) for row in rows])

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._connection.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._connection.commit()

    def known_hashes(self) -> dict[str, str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT doc_id, content_hash FROM documents"
            ).fetchall()
        return {row["doc_id"]: row["content_hash"] for row in rows}

    def document_count(self) -> int:
        with self._lock:
            return self._connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def chunk_count(self) -> int:
        with self._lock:
            return self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def _document_from_row(row: sqlite3.Row) -> Document:
    return Document(
        doc_id=row["doc_id"],
        path=row["path"],
        filetype=row["filetype"],
        content_hash=row["content_hash"],
        mtime=row["mtime"],
        page_count=row["page_count"],
        needs_ocr=bool(row["needs_ocr"]),
    )


def _chunk_from_row(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        text=row["text"],
        chunk_index=row["chunk_index"],
        start_offset=row["start_offset"],
        end_offset=row["end_offset"],
        page_number=row["page_number"],
    )
