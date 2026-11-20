"""BM25 index (ARCHITECTURE.md §11, §16).

Persistence is **plain JSON of the tokenized corpus**, never a pickle of the `BM25Okapi`
object: loading a tampered or corrupted pickle can execute arbitrary code (§11, §14). The
scorer is rebuilt from the stored tokens at load time.

The index holds ids and tokens only — chunk text lives in the sqlite store (§4).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from rank_bm25 import BM25Okapi

from voicefind.common.types import Chunk

TOKENIZER_NAME = "simple_lowercase_word_v1"
FORMAT_VERSION = 1

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Shared by index build and query time — the two MUST agree, or scores are meaningless.
    The tokenizer name is persisted with the index so a mismatch is detectable."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, chunk_ids: list[str] | None = None, corpus: list[list[str]] | None = None):
        self.chunk_ids: list[str] = list(chunk_ids or [])
        self.corpus: list[list[str]] = [list(tokens) for tokens in (corpus or [])]
        if len(self.chunk_ids) != len(self.corpus):
            raise ValueError("chunk_ids and corpus must have the same length")
        self._scorer: BM25Okapi | None = None
        self._terms: list[set[str]] | None = None

    @classmethod
    def build(cls, chunks: Iterable[Chunk]) -> BM25Index:
        chunk_ids: list[str] = []
        corpus: list[list[str]] = []
        for chunk in chunks:
            chunk_ids.append(chunk.chunk_id)
            corpus.append(tokenize(chunk.text))
        return cls(chunk_ids, corpus)

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "tokenizer": TOKENIZER_NAME,
            "chunk_ids": self.chunk_ids,
            "corpus": self.corpus,
        }
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        version = payload.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported BM25 index format version: {version!r}")

        tokenizer = payload.get("tokenizer")
        if tokenizer != TOKENIZER_NAME:
            raise ValueError(
                f"Index was built with tokenizer {tokenizer!r}, "
                f"but this build uses {TOKENIZER_NAME!r}; rebuild the index"
            )

        return cls(payload["chunk_ids"], payload["corpus"])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k (chunk_id, score), descending by score.

        Candidates are filtered by actual query-term overlap, NOT by `score > 0`: BM25 IDF goes
        negative for a term present in every document (rank_bm25 then floors it with an epsilon),
        so a genuine match can score <= 0 — most visibly in a single-document corpus, where a
        perfect match would otherwise be dropped entirely.

        Ties break on chunk_id so ordering is deterministic across runs — rank order feeds the
        evaluation metrics, so it must not depend on iteration order (§10)."""
        if k <= 0 or not self.chunk_ids:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        query_terms = set(tokens)
        scores = self._ensure_scorer().get_scores(tokens)
        matches = [
            (chunk_id, float(score))
            for chunk_id, score, terms in zip(self.chunk_ids, scores, self._term_sets())
            if query_terms & terms
        ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:k]

    def _ensure_scorer(self) -> BM25Okapi:
        if self._scorer is None:
            self._scorer = BM25Okapi(self.corpus)
        return self._scorer

    def _term_sets(self) -> list[set[str]]:
        if self._terms is None:
            self._terms = [set(tokens) for tokens in self.corpus]
        return self._terms
