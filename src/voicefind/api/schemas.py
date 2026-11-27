"""API request/response models (ARCHITECTURE.md §12).

Deliberately mirrors the domain types rather than exposing them directly, so the HTTP contract
can stay stable while internals evolve. Chunk text is included (it is the user's own content on
their own machine) but file paths are returned too, so the UI can show provenance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FilterSpec(BaseModel):
    """Optional metadata filters (§6). Omitted entirely by default."""

    file_type: str | None = None
    filename_pattern: str | None = None
    folder_prefix: str | None = None
    modified_after: float | None = None
    modified_before: float | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    condition: str | None = Field(
        default=None,
        description="bm25_only | dense_only | hybrid_rrf | hybrid_rerank; defaults to the best "
        "available configuration",
    )
    k: int | None = Field(default=None, ge=1, le=100)
    filters: FilterSpec | None = None
    generate_answer: bool = Field(
        default=False,
        description="Ask for a grounded answer. Ignored when no RAG backend is configured; "
        "search results are returned either way (§1).",
    )


class PassageOut(BaseModel):
    chunk_id: str
    text: str
    page_number: int | None = None
    start_offset: int
    end_offset: int


class SearchHit(BaseModel):
    doc_id: str
    rank: int
    score: float
    path: str
    filename: str
    filetype: str
    supporting_passage: PassageOut


class SearchResponse(BaseModel):
    query: str
    condition: str
    hits: list[SearchHit]
    # None whenever no answer was requested, no backend is configured, or generation failed —
    # retrieval results stand on their own (§1).
    answer: str | None = None
    answer_citations: list[str] = Field(default_factory=list)
    answer_model: str | None = None


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1)


class AnswerRequest(BaseModel):
    """Answer from passages the client already holds, so results can render before the slower
    answer arrives without running retrieval twice."""

    query: str = Field(min_length=1)
    chunk_ids: list[str] = Field(min_length=1, max_length=20)


class AnswerResponse(BaseModel):
    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    model: str | None = None
    refused: bool = False
    # False when the model cited none of the passages it was given: the text may come from its
    # general training data rather than the user's documents, so clients must not present it
    # as an answer from the files.
    grounded: bool = True


class TranscriptionResponse(BaseModel):
    text: str
    model_name: str
    segments: list[dict]


class IndexResponse(BaseModel):
    indexed: int
    unchanged: int
    deleted: int
    skipped_ocr: int
    skipped_unreadable: int = 0
    chunks: int


class StatusResponse(BaseModel):
    documents: int
    chunks: int
    capabilities: dict
    available_conditions: list[str]
    roots: list[str]
