"""Reciprocal Rank Fusion (ARCHITECTURE.md §4, §16).

RRF is **rank-only by design**: score(chunk) = sum over lists of 1/(rrf_k + rank). Raw scores are
never mixed, because BM25 scores and cosine similarities are on incomparable scales — using ranks
is what makes the hybrid condition well-defined without score normalization (§4).

`rrf_k` defaults to 60, the constant from Cormack et al.'s original RRF paper, and is config-
exposed rather than hardcoded (§16).
"""

from __future__ import annotations

from collections.abc import Sequence

from voicefind.common.types import FusedResult, RetrievalResult

DEFAULT_RRF_K = 60


class RRFFuser:
    def __init__(self, rrf_k: int = DEFAULT_RRF_K) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.rrf_k = rrf_k

    def fuse(
        self,
        result_lists: Sequence[Sequence[RetrievalResult]],
        k: int,
    ) -> list[FusedResult]:
        """Fuse N ranked lists into one top-`k` ranking.

        `k` is how many fused results to return; `self.rrf_k` is the RRF smoothing constant —
        two different things that both get called "k" in the literature.

        Ties break on chunk_id for run-to-run reproducibility (§10).
        """
        if k <= 0:
            return []

        scores: dict[str, float] = {}
        ranks: dict[str, dict[str, int]] = {}

        for results in result_lists:
            for result in results:
                scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1.0 / (
                    self.rrf_k + result.rank
                )
                # Keep the best rank per source: a chunk can appear in two lists from the same
                # source (e.g. an ablation fusing two dense models), and both still contribute
                # to the score above — this map is provenance, not the score itself.
                per_source = ranks.setdefault(result.chunk_id, {})
                existing = per_source.get(result.source)
                if existing is None or result.rank < existing:
                    per_source[result.source] = result.rank

        fused = [
            FusedResult(
                chunk_id=chunk_id,
                rrf_score=score,
                contributing_ranks=dict(sorted(ranks[chunk_id].items())),
            )
            for chunk_id, score in scores.items()
        ]
        fused.sort(key=lambda result: (-result.rrf_score, result.chunk_id))
        return fused[:k]
