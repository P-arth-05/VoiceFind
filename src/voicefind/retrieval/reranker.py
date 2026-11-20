"""Cross-encoder reranker (ARCHITECTURE.md §4, §16).

The reranker scores (query, chunk) pairs jointly, which is far more accurate than comparing
independent embeddings but far too slow for the whole corpus — so it only ever sees the
candidate pool handed to it by the caller (§4). That constraint is structural here: `rerank`
takes an explicit candidate list and has no access to an index.

The default model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is zero-shot on personal documents;
§10 asks for that to be reported as a limitation rather than treated as in-domain.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from voicefind.common.types import Chunk, RerankedResult

DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderScorer(Protocol):
    model_name: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        """Relevance score per (query, passage) pair, higher is more relevant."""
        ...


class SentenceTransformerCrossEncoder:
    """Lazy-loading wrapper: no model is fetched until the first `score` call."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = None

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        if not pairs:
            return []
        scores = self._ensure_model().predict(
            [list(pair) for pair in pairs],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self._device)
        return self._model


class CrossEncoderReranker:
    def __init__(self, scorer: CrossEncoderScorer) -> None:
        self.scorer = scorer

    def rerank(self, query: str, candidates: Sequence[Chunk], k: int) -> list[RerankedResult]:
        """Re-score `candidates` for `query` and return the top `k`.

        Ties break on chunk_id so ordering is reproducible across runs (§10)."""
        if k <= 0 or not candidates or not query.strip():
            return []

        scores = self.scorer.score([(query, candidate.text) for candidate in candidates])
        if len(scores) != len(candidates):
            raise ValueError(
                f"scorer returned {len(scores)} scores for {len(candidates)} candidates"
            )

        reranked = [
            RerankedResult(chunk_id=candidate.chunk_id, cross_encoder_score=float(score))
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda result: (-result.cross_encoder_score, result.chunk_id))
        return reranked[:k]
