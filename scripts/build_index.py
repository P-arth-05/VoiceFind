"""Index the configured document roots from the command line.

    python scripts/build_index.py --config configs/default.yaml

Incremental by default: unchanged files cost nothing, edited files have their stale chunks
replaced, deleted files are purged (ARCHITECTURE.md §7).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voicefind.chunking.sliding_window import SlidingWindowChunker  # noqa: E402
from voicefind.common.config import load_config  # noqa: E402
from voicefind.common.logging import configure_logging  # noqa: E402
from voicefind.indexing.bm25_index import BM25Index  # noqa: E402
from voicefind.indexing.embedder import SentenceTransformerEmbedder  # noqa: E402
from voicefind.indexing.store import ChunkStore  # noqa: E402
from voicefind.pipeline.index_pipeline import default_loaders, index_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or refresh the VoiceFind indexes")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--no-dense",
        action="store_true",
        help="skip the embedding index (BM25 only, no model download)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    configure_logging(config.logging)

    if not config.ingestion.roots:
        print(
            "No document roots configured. Set ingestion.roots in your config — scanning is "
            "opt-in, and the scanner refuses paths outside configured roots.",
            file=sys.stderr,
        )
        return 1

    embedder = None if args.no_dense else SentenceTransformerEmbedder(config.retrieval.embedding_model)

    store = ChunkStore(config.paths.store_db)
    try:
        bundle, report = index_corpus(
            config.ingestion.roots,
            store,
            chunker=SlidingWindowChunker(
                chunk_size_words=config.chunking.chunk_size_words,
                chunk_overlap_words=config.chunking.chunk_overlap_words,
            ),
            loaders=default_loaders(config.ingestion.pdf_min_chars_per_page),
            embedder=embedder,
        )

        bundle.bm25.save(config.paths.bm25_index)
        if bundle.dense is not None:
            dense_path = Path(config.paths.index_dir) / "dense.faiss"
            bundle.dense.save(dense_path)

        print(
            f"indexed {report.indexed}, unchanged {report.unchanged}, deleted {report.deleted}, "
            f"skipped (needs OCR) {report.skipped_ocr}, passages {report.chunks}"
        )
        if report.skipped_ocr:
            print(
                f"{report.skipped_ocr} PDF(s) had no extractable text and were skipped; "
                "OCR is out of scope for v1."
            )
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
