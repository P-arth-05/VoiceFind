"""ASR error measurement (ARCHITECTURE.md §9, §15).

WER is computed against the human `reference_transcript`, never against `typed_text`: the typed
query is a *different phrasing* of the same intent, so scoring Whisper against it would conflate
transcription error with paraphrase (§10's ASR-confound warning).

Text normalization affects the reported number, so the choice is explicit and recorded with
every run rather than buried: lowercase, strip punctuation, collapse whitespace.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NORMALIZER_NAME = "lower_strip_punct_v1"

_PUNCTUATION = re.compile(r"[^\w\s']")


def normalize_transcript(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_PUNCTUATION.sub(" ", folded).split())


def words(text: str) -> list[str]:
    return normalize_transcript(text).split()


@dataclass
class WERResult:
    reference_words: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        return self.errors / self.reference_words

    @property
    def is_exact_match(self) -> bool:
        return self.errors == 0

    def as_dict(self) -> dict:
        return {
            "wer": self.wer,
            "reference_words": self.reference_words,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "errors": self.errors,
            "exact_match": self.is_exact_match,
        }


def word_error_rate(reference: str, hypothesis: str) -> WERResult:
    """Levenshtein alignment over words, reported as substitutions/deletions/insertions.

    An empty reference raises: WER is undefined with no reference words, and silently returning
    0.0 or inf would corrupt any mean computed over the dataset.
    """
    reference_words = words(reference)
    hypothesis_words = words(hypothesis)

    if not reference_words:
        raise ValueError(
            "Cannot compute WER against an empty reference transcript — fix the dataset row "
            "rather than scoring it"
        )

    substitutions, deletions, insertions = _align(reference_words, hypothesis_words)
    return WERResult(
        reference_words=len(reference_words),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
    )


def _align(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    # cost[i][j] = (total_errors, substitutions, deletions, insertions)
    cost = [[(0, 0, 0, 0)] * columns for _ in range(rows)]

    for i in range(1, rows):
        cost[i][0] = (i, 0, i, 0)
    for j in range(1, columns):
        cost[0][j] = (j, 0, 0, j)

    for i in range(1, rows):
        for j in range(1, columns):
            if reference[i - 1] == hypothesis[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
                continue

            total_s, s, d, ins = cost[i - 1][j - 1]
            substitute = (total_s + 1, s + 1, d, ins)
            total_d, s_d, d_d, ins_d = cost[i - 1][j]
            delete = (total_d + 1, s_d, d_d + 1, ins_d)
            total_i, s_i, d_i, ins_i = cost[i][j - 1]
            insert = (total_i + 1, s_i, d_i, ins_i + 1)

            cost[i][j] = min(substitute, delete, insert, key=lambda option: option[0])

    _, substitutions, deletions, insertions = cost[-1][-1]
    return substitutions, deletions, insertions


def transcript_diff(reference: str, hypothesis: str) -> list[dict]:
    """Word-level differences, so a retrieval-score delta can be attributed to specific
    transcription errors rather than treated as unexplained noise (§9)."""
    import difflib

    reference_words = words(reference)
    hypothesis_words = words(hypothesis)
    matcher = difflib.SequenceMatcher(a=reference_words, b=hypothesis_words, autojunk=False)

    differences: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        differences.append(
            {
                "type": {"replace": "substitution", "delete": "deletion", "insert": "insertion"}[tag],
                "reference": " ".join(reference_words[i1:i2]),
                "hypothesis": " ".join(hypothesis_words[j1:j2]),
            }
        )
    return differences


def corpus_wer(pairs: list[tuple[str, str]]) -> dict:
    """Aggregate WER over (reference, hypothesis) pairs.

    Reports both the corpus-level rate (total errors / total reference words, the standard ASR
    figure) and the mean of per-query rates, which is what pairs with per-query retrieval
    metrics. They differ whenever queries have unequal length, so both are recorded.
    """
    if not pairs:
        raise ValueError("No transcript pairs to score")

    results = [word_error_rate(reference, hypothesis) for reference, hypothesis in pairs]
    total_errors = sum(result.errors for result in results)
    total_words = sum(result.reference_words for result in results)

    return {
        "normalizer": NORMALIZER_NAME,
        "queries": len(results),
        "corpus_wer": total_errors / total_words,
        "mean_query_wer": sum(result.wer for result in results) / len(results),
        "exact_match_rate": sum(result.is_exact_match for result in results) / len(results),
        "total_errors": total_errors,
        "total_reference_words": total_words,
        "substitutions": sum(result.substitutions for result in results),
        "deletions": sum(result.deletions for result in results),
        "insertions": sum(result.insertions for result in results),
    }
