"""Shared data models (ARCHITECTURE.md §5). Each milestone adds the models it actually needs:
M1 adds Document and the identity helpers; later milestones add Chunk, RetrievalResult, etc."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Literal

SUPPORTED_FILETYPES: tuple[str, ...] = ("pdf", "docx", "pptx", "txt")

_HASH_READ_SIZE = 1024 * 1024


def normalize_path(path: str | Path) -> str:
    """Absolute, symlink-resolved, forward-slash path; case-folded only where the filesystem
    itself is case-insensitive (Windows/macOS), so that two spellings of one file yield one
    doc_id without wrongly merging distinct files on case-sensitive filesystems."""
    resolved = Path(path).resolve().as_posix()
    if sys.platform in ("win32", "darwin"):
        resolved = resolved.casefold()
    return resolved


def compute_doc_id(path: str | Path) -> str:
    """Identity follows the PATH, not the content (§5): a rename is a new document, and an edit
    to the same path keeps the same doc_id."""
    return hashlib.sha256(normalize_path(path).encode("utf-8")).hexdigest()


def compute_content_hash(path: str | Path) -> str:
    """SHA-256 of file bytes — used only for change detection, decoupled from identity (§5)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_HASH_READ_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def compute_chunk_id(doc_id: str, content_hash: str, chunk_index: int) -> str:
    """Deterministic and content-aware (§5): because content_hash is part of the id, editing a
    document changes every one of its chunk_ids, so chunks from the previous content_hash are
    unambiguous to purge during incremental indexing."""
    return hashlib.sha256(f"{doc_id}:{content_hash}:{chunk_index}".encode("utf-8")).hexdigest()


def filetype_of(path: str | Path) -> str | None:
    suffix = Path(path).suffix.lower().lstrip(".")
    return suffix if suffix in SUPPORTED_FILETYPES else None


@dataclass
class Document:
    doc_id: str
    path: str
    filetype: str
    content_hash: str
    mtime: float
    page_count: int | None = None
    needs_ocr: bool = False


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    start_offset: int
    end_offset: int
    page_number: int | None = None


@dataclass
class RetrievalResult:
    chunk_id: str
    score: float
    rank: int
    source: Literal["bm25", "dense"]

    @property
    def native_score(self) -> float:
        """Adapter for the RankedChunk protocol (§5). Lets the aggregator read one uniform
        score field across RetrievalResult/FusedResult/RerankedResult without those scores
        becoming comparable to each other."""
        return self.score


@dataclass
class FusedResult:
    chunk_id: str
    rrf_score: float
    contributing_ranks: dict[str, int] = dataclass_field(default_factory=dict)

    @property
    def native_score(self) -> float:
        """Adapter for the RankedChunk protocol (§5)."""
        return self.rrf_score


@dataclass
class RerankedResult:
    chunk_id: str
    cross_encoder_score: float

    @property
    def native_score(self) -> float:
        """Adapter for the RankedChunk protocol (§5)."""
        return self.cross_encoder_score


@dataclass
class QueryFilters:
    """Optional metadata filters (§6). Disabled by default, and excluded from the four primary
    ablation conditions unless evaluated as its own separate condition."""

    file_type: str | None = None
    filename_pattern: str | None = None
    folder_prefix: str | None = None
    modified_after: float | None = None
    modified_before: float | None = None

    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.file_type,
                self.filename_pattern,
                self.folder_prefix,
                self.modified_after,
                self.modified_before,
            )
        )


@dataclass
class ASRResult:
    """A Whisper hypothesis (§5). This becomes `QueryRecord.asr_transcript` — never
    `reference_transcript`, which must come from a human (§15)."""

    text: str
    segments: list[dict] = dataclass_field(default_factory=list)
    model_name: str = ""


@dataclass
class QueryRecord:
    """Evaluation dataset unit (§5). `intent_id` is the ONLY valid join key for scoring: a typed
    query and its spoken counterpart share an intent and are therefore scored against identical
    qrel rows (§9).

    The three text fields are deliberately separate and never merged (§10):
    - typed_text: how the query was typed
    - reference_transcript: human-verified verbatim transcript of what was actually spoken
    - asr_transcript: Whisper's hypothesis, the thing under test
    """

    query_id: str
    intent_id: str
    typed_text: str
    audio_path: str | None = None
    reference_transcript: str | None = None
    asr_transcript: str | None = None
    asr_model: str | None = None


@dataclass
class RelevanceJudgment:
    """Document-level ground truth, keyed by intent rather than query_id so both query sources
    share one judgment (§8, §9)."""

    intent_id: str
    doc_id: str
    grade: int


@dataclass
class AggregatedDocResult:
    """The unit nDCG/MRR/Recall are computed over (§8). `score` is the winning chunk's
    native_score, carried through verbatim for display/debugging — it is NOT comparable across
    retrieval conditions, and only `rank` order feeds the metrics."""

    doc_id: str
    rank: int
    score: float
    supporting_passage: Chunk
