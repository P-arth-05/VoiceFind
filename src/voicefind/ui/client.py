"""Thin HTTP client for the VoiceFind API (ARCHITECTURE.md §12).

Kept separate from the Streamlit module so the UI's logic is testable without starting a
browser session: Streamlit scripts are hard to unit-test, plain functions are not.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 120.0


class ApiError(RuntimeError):
    """An API call failed. Carries the server's explanation so the UI can show it verbatim —
    a 400 from an unavailable condition is information the user needs, not noise."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class VoiceFindClient:
    base_url: str = DEFAULT_BASE_URL
    timeout: float = DEFAULT_TIMEOUT

    def status(self) -> dict:
        return self._json("GET", "/status")

    def reindex(self) -> dict:
        return self._json("POST", "/index")

    def search(
        self,
        query: str,
        condition: str | None = None,
        k: int | None = None,
        filters: dict | None = None,
        generate_answer: bool = False,
    ) -> dict:
        payload: dict = {"query": query, "generate_answer": generate_answer}
        if condition:
            payload["condition"] = condition
        if k:
            payload["k"] = k
        if filters:
            payload["filters"] = filters
        return self._json("POST", "/search", json=payload)

    def transcribe(self, audio_bytes: bytes, filename: str = "query.wav") -> dict:
        return self._json(
            "POST",
            "/transcribe",
            files={"audio": (filename, audio_bytes, "audio/wav")},
        )

    def speak(self, text: str) -> bytes:
        response = self._request("POST", "/speak", json={"text": text})
        return response.content

    def _json(self, method: str, path: str, **kwargs) -> dict:
        return self._request(method, path, **kwargs).json()

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                response = client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise ApiError(
                f"Could not reach the VoiceFind API at {self.base_url}: {error}"
            ) from error

        if response.status_code >= 400:
            raise ApiError(_detail(response), status_code=response.status_code)
        return response


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:200]}"
    detail = body.get("detail", body) if isinstance(body, dict) else body
    return f"HTTP {response.status_code}: {detail}"


CONDITION_LABELS = {
    "bm25_only": "BM25 only (keyword)",
    "dense_only": "Dense only (semantic)",
    "hybrid_rrf": "Hybrid RRF",
    "hybrid_rerank": "Hybrid RRF + reranking",
}


def describe_condition(condition: str) -> str:
    return CONDITION_LABELS.get(condition, condition)


def build_filters(
    file_type: str | None,
    filename_pattern: str | None,
    folder_prefix: str | None,
) -> dict | None:
    """Only send filters the user actually set — an all-empty filter object would still count
    as 'filtering enabled' on the server (§6)."""
    filters = {
        "file_type": file_type or None,
        "filename_pattern": filename_pattern or None,
        "folder_prefix": folder_prefix or None,
    }
    active = {key: value for key, value in filters.items() if value}
    return active or None
