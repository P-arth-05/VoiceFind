"""Indexing and status routes (ARCHITECTURE.md §12)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from voicefind.api.schemas import IndexResponse, StatusResponse

router = APIRouter()


def _state(request: Request):
    state = getattr(request.app.state, "voicefind", None)
    if state is None:
        raise HTTPException(status_code=503, detail="Application state is not initialized")
    return state


@router.post("/index", response_model=IndexResponse)
def reindex(request: Request) -> IndexResponse:
    """Re-scan the configured roots. Incremental: unchanged files cost nothing (§7)."""
    state = _state(request)
    if not state.config.ingestion.roots:
        raise HTTPException(
            status_code=400,
            detail="No document roots are configured. Set ingestion.roots — scanning is opt-in "
            "and the scanner refuses paths outside configured roots.",
        )

    report = state.reindex()
    return IndexResponse(
        indexed=report.indexed,
        unchanged=report.unchanged,
        deleted=report.deleted,
        skipped_ocr=report.skipped_ocr,
        skipped_unreadable=report.skipped_unreadable,
        chunks=report.chunks,
    )


@router.get("/status", response_model=StatusResponse)
def status(request: Request) -> StatusResponse:
    state = _state(request)
    return StatusResponse(
        documents=state.store.document_count(),
        chunks=state.store.chunk_count(),
        capabilities=state.capabilities.as_dict(),
        available_conditions=[c.value for c in state.available_conditions()],
        roots=list(state.config.ingestion.roots),
    )
