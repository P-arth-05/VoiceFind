"""Search and voice-query routes (ARCHITECTURE.md §12, §14).

Search works with no optional backend configured. Requesting a condition whose components are
missing is a 400 with an explanation, never a silent fallback to a different condition — a
fallback would mean the user got results from a method they did not ask for (§9).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.responses import Response

from voicefind.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    PassageOut,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SpeakRequest,
    TranscriptionResponse,
)
from voicefind.common.types import QueryFilters
from voicefind.pipeline.query_pipeline import Condition

logger = logging.getLogger(__name__)
router = APIRouter()


def _state(request: Request):
    state = getattr(request.app.state, "voicefind", None)
    if state is None or state.pipeline is None:
        raise HTTPException(status_code=503, detail="Index is not ready")
    return state


def _resolve_condition(state, requested: str | None) -> Condition:
    available = state.available_conditions()
    if not available:
        raise HTTPException(status_code=503, detail="No retrieval condition is available")

    if requested is None:
        # Prefer the richest configured pipeline (§2's live default), degrading only as far as
        # the configured components require.
        for candidate in reversed(list(Condition)):
            if candidate in available:
                return candidate
        return available[0]

    try:
        condition = Condition(requested)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown condition {requested!r}; expected one of "
            f"{[c.value for c in Condition]}",
        ) from None

    if condition not in available:
        raise HTTPException(
            status_code=400,
            detail=f"Condition {condition.value!r} requires components that are not configured. "
            f"Available: {[c.value for c in available]}",
        )
    return condition


@router.post("/search", response_model=SearchResponse)
def search(request: Request, payload: SearchRequest) -> SearchResponse:
    state = _state(request)
    condition = _resolve_condition(state, payload.condition)

    filters = None
    if payload.filters is not None:
        filters = QueryFilters(**payload.filters.model_dump())

    results = state.pipeline.search(
        payload.query, condition=condition, k=payload.k, filters=filters
    )

    hits: list[SearchHit] = []
    for result in results:
        document = state.store.get_document(result.doc_id)
        if document is None:
            logger.warning("Search returned doc_id %s with no stored document", result.doc_id)
            continue
        passage = result.supporting_passage
        hits.append(
            SearchHit(
                doc_id=result.doc_id,
                rank=result.rank,
                score=result.score,
                path=document.path,
                filename=Path(document.path).name,
                filetype=document.filetype,
                supporting_passage=PassageOut(
                    chunk_id=passage.chunk_id,
                    text=passage.text,
                    page_number=passage.page_number,
                    start_offset=passage.start_offset,
                    end_offset=passage.end_offset,
                ),
            )
        )

    answer_text: str | None = None
    citations: list[str] = []
    answer_model: str | None = None

    if payload.generate_answer and state.capabilities.answer_generation and hits:
        answer = state.answer_generator.generate(
            payload.query, [result.supporting_passage for result in results]
        )
        # An uncited answer may not come from the user's files at all, and the simple fallback
        # UI has no way to caveat it, so it is withheld there.
        if answer.text and answer.grounded:
            answer_text = answer.text
            citations = answer.citations
            answer_model = answer.model_name

    return SearchResponse(
        query=payload.query,
        condition=condition.value,
        hits=hits,
        answer=answer_text,
        answer_citations=citations,
        answer_model=answer_model,
    )


@router.post("/answer", response_model=AnswerResponse)
def answer(request: Request, payload: AnswerRequest) -> AnswerResponse:
    """Grounded answer over specific passages, in the order given (§12)."""
    state = _state(request)
    if not state.capabilities.answer_generation:
        raise HTTPException(
            status_code=503,
            detail="Answer generation is unavailable: no local language model is configured",
        )

    passages = state.store.get_chunks(payload.chunk_ids)
    if not passages:
        raise HTTPException(status_code=404, detail="None of the given passages exist in the index")

    result = state.answer_generator.generate(payload.query, passages)
    if not result.text:
        # Generation failed; the search results the client already shows stand on their own (§1).
        return AnswerResponse(answer=None, model=result.model_name)
    return AnswerResponse(
        answer=result.text,
        citations=result.citations,
        model=result.model_name,
        refused=result.is_refusal,
        grounded=result.grounded,
    )


@router.post("/speak")
def speak(request: Request, payload: SpeakRequest) -> Response:
    """Synthesize speech locally and return WAV bytes. Nothing is persisted (§14)."""
    state = _state(request)
    if not state.capabilities.spoken_answers:
        raise HTTPException(
            status_code=503,
            detail="Spoken answers are unavailable: no TTS backend is configured",
        )

    audio = state.tts.synthesize(payload.text)
    if not audio:
        raise HTTPException(status_code=500, detail="Speech synthesis produced no audio")
    return Response(content=audio, media_type="audio/wav")


@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe(request: Request, audio: UploadFile = File(...)) -> TranscriptionResponse:
    """Transcribe an uploaded recording locally.

    The upload is written to a temporary file, transcribed, then deleted: recorded audio is
    transient by default and never retained server-side unless the user opts in (§14).
    """
    state = _state(request)
    if state.transcriber is None:
        raise HTTPException(
            status_code=503,
            detail="Voice queries are unavailable: no ASR backend is configured",
        )

    suffix = Path(audio.filename or "recording.wav").suffix or ".wav"
    # mkstemp hands back an open descriptor; it must be closed before the path can be written
    # and unlinked on Windows.
    handle, name = tempfile.mkstemp(suffix=suffix)
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_bytes(await audio.read())
        result = state.transcriber.transcribe(temporary)
    finally:
        temporary.unlink(missing_ok=True)

    return TranscriptionResponse(
        text=result.text, model_name=result.model_name, segments=result.segments
    )
