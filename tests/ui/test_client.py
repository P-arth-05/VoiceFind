"""Tests for the UI's API client against a real running API — no mocks of our own code."""

from pathlib import Path

import pytest

from voicefind.api.main import create_app
from voicefind.api.state import build_state
from voicefind.common.config import AppConfig, ChunkingConfig, IngestionConfig, RetrievalConfig
from voicefind.indexing.store import ChunkStore
from voicefind.ui.client import (
    ApiError,
    VoiceFindClient,
    build_filters,
    describe_condition,
)

CORPUS = {
    "deadlock.txt": "Deadlock needs circular wait and mutual exclusion to happen.",
    "paging.txt": "Paging maps virtual pages to frames and raises page faults.",
}


def test_status(api):
    status = api.client().status()

    assert status["documents"] == 2
    assert status["available_conditions"] == ["bm25_only"]


def test_search_returns_hits(api):
    response = api.client().search("deadlock circular wait")

    assert response["hits"][0]["filename"] == "deadlock.txt"
    assert response["answer"] is None


def test_search_with_condition(api):
    response = api.client().search("deadlock", condition="bm25_only")

    assert response["condition"] == "bm25_only"


def test_search_with_filters(api):
    response = api.client().search(
        "page deadlock", filters={"filename_pattern": "paging*"}
    )

    assert all(hit["filename"] == "paging.txt" for hit in response["hits"])


def test_search_with_k(api):
    assert len(api.client().search("page deadlock wait", k=1)["hits"]) == 1


def test_reindex(api):
    report = api.client().reindex()

    assert report["unchanged"] == 2


def test_unavailable_condition_surfaces_the_servers_explanation(api):
    """The user needs to see *why* a condition was refused, not a generic failure."""
    with pytest.raises(ApiError) as error:
        api.client().search("deadlock", condition="hybrid_rerank")

    assert error.value.status_code == 400
    assert "not configured" in str(error.value)


def test_speak_unavailable_is_reported(api):
    with pytest.raises(ApiError) as error:
        api.client().speak("hello")

    assert error.value.status_code == 503


def test_transcribe_unavailable_is_reported(api):
    with pytest.raises(ApiError) as error:
        api.client().transcribe(b"fake audio")

    assert error.value.status_code == 503


def test_unreachable_api_gives_an_actionable_message():
    client = VoiceFindClient(base_url="http://127.0.0.1:1", timeout=1.0)

    with pytest.raises(ApiError, match="Could not reach the VoiceFind API"):
        client.status()


def test_describe_condition_labels_all_four():
    for condition in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"):
        assert describe_condition(condition) != condition


def test_describe_condition_passes_through_unknown():
    assert describe_condition("something_new") == "something_new"


def test_build_filters_omits_empty_values():
    assert build_filters("", "", "") is None
    assert build_filters("pdf", "", "") == {"file_type": "pdf"}
    assert build_filters("", "notes*", "/docs") == {
        "filename_pattern": "notes*",
        "folder_prefix": "/docs",
    }


def test_build_filters_returns_none_rather_than_empty_dict():
    """An empty filter object still counts as 'filtering enabled' server-side (§6)."""
    assert build_filters(None, None, None) is None
