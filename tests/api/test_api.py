import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voicefind.api.main import create_app
from voicefind.api.state import build_state
from voicefind.common.config import AppConfig, ChunkingConfig, IngestionConfig, RetrievalConfig
from voicefind.indexing.store import ChunkStore
from voicefind.retrieval.reranker import CrossEncoderReranker

CORPUS = {
    "deadlock.txt": "Deadlock needs circular wait and mutual exclusion to happen at all.",
    "paging.txt": "Paging maps virtual pages to frames and raises a page fault on a miss.",
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    for name, text in CORPUS.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def config_for(corpus: Path) -> AppConfig:
    return AppConfig(
        ingestion=IngestionConfig(roots=[str(corpus)]),
        chunking=ChunkingConfig(chunk_size_words=12, chunk_overlap_words=3),
        retrieval=RetrievalConfig(retrieval_pool_size=20, rerank_pool_size=10, top_k=5),
    )


def client_for(corpus: Path, **kwargs) -> TestClient:
    """`load_models=False` keeps the API fully offline — the BM25-only deployment shape."""
    state = build_state(config_for(corpus), store=ChunkStore(), load_models=False, **kwargs)
    return TestClient(create_app(state=state))


@pytest.fixture
def bm25_client(corpus: Path):
    with client_for(corpus) as client:
        yield client


@pytest.fixture
def full_client(corpus: Path, embedder, cross_encoder, transcriber):
    with client_for(
        corpus,
        embedder=embedder,
        reranker=CrossEncoderReranker(cross_encoder),
        transcriber=transcriber,
    ) as client:
        yield client


def test_health(bm25_client: TestClient):
    assert bm25_client.get("/health").json() == {"status": "ok"}


def test_search_works_with_no_models_configured(bm25_client: TestClient):
    """§1: retrieval must be a complete product with no dense/rerank/ASR/RAG/TTS backend."""
    response = bm25_client.post("/search", json={"query": "deadlock circular wait"})

    assert response.status_code == 200
    body = response.json()
    assert body["condition"] == "bm25_only"
    assert body["hits"]
    assert body["hits"][0]["filename"] == "deadlock.txt"
    assert body["answer"] is None


def test_search_returns_supporting_passage_and_provenance(bm25_client: TestClient):
    body = bm25_client.post("/search", json={"query": "page fault"}).json()

    hit = body["hits"][0]
    assert hit["filename"] == "paging.txt"
    assert hit["path"].endswith("paging.txt")
    assert hit["filetype"] == "txt"
    assert "page" in hit["supporting_passage"]["text"].lower()
    assert hit["supporting_passage"]["chunk_id"]


def test_search_ranks_are_contiguous(bm25_client: TestClient):
    body = bm25_client.post("/search", json={"query": "wait page"}).json()

    assert [hit["rank"] for hit in body["hits"]] == list(range(1, len(body["hits"]) + 1))


def test_search_respects_k(bm25_client: TestClient):
    body = bm25_client.post("/search", json={"query": "wait page", "k": 1}).json()

    assert len(body["hits"]) == 1


def test_search_rejects_empty_query(bm25_client: TestClient):
    assert bm25_client.post("/search", json={"query": ""}).status_code == 422


def test_search_with_no_matches_returns_empty_hits(bm25_client: TestClient):
    body = bm25_client.post("/search", json={"query": "zzz unrelated vocabulary"}).json()

    assert body["hits"] == []


def test_unavailable_condition_is_rejected_not_silently_substituted(bm25_client: TestClient):
    """A silent fallback would give results from a method the caller did not ask for (§9)."""
    response = bm25_client.post(
        "/search", json={"query": "deadlock", "condition": "hybrid_rerank"}
    )

    assert response.status_code == 400
    assert "not configured" in response.json()["detail"]


def test_unknown_condition_is_rejected(bm25_client: TestClient):
    response = bm25_client.post("/search", json={"query": "deadlock", "condition": "magic"})

    assert response.status_code == 400
    assert "Unknown condition" in response.json()["detail"]


def test_explicit_condition_is_honoured(full_client: TestClient):
    for condition in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"):
        body = full_client.post(
            "/search", json={"query": "deadlock circular wait", "condition": condition}
        ).json()
        assert body["condition"] == condition
        assert body["hits"][0]["filename"] == "deadlock.txt"


def test_default_condition_uses_the_richest_available(full_client: TestClient):
    body = full_client.post("/search", json={"query": "deadlock"}).json()

    assert body["condition"] == "hybrid_rerank"


def test_filters_narrow_results(bm25_client: TestClient):
    body = bm25_client.post(
        "/search",
        json={"query": "page fault deadlock", "filters": {"filename_pattern": "paging*"}},
    ).json()

    assert body["hits"]
    assert all(hit["filename"] == "paging.txt" for hit in body["hits"])


def test_filters_are_absent_by_default(bm25_client: TestClient):
    unfiltered = bm25_client.post("/search", json={"query": "page fault deadlock"}).json()
    filtered = bm25_client.post(
        "/search",
        json={"query": "page fault deadlock", "filters": {"file_type": "pdf"}},
    ).json()

    assert len(unfiltered["hits"]) > len(filtered["hits"])


def test_status_reports_capabilities_and_conditions(bm25_client: TestClient):
    body = bm25_client.get("/status").json()

    assert body["documents"] == 2
    assert body["chunks"] > 0
    assert body["available_conditions"] == ["bm25_only"]
    assert body["capabilities"]["dense_retrieval"] is False
    assert body["capabilities"]["answer_generation"] is False
    assert body["capabilities"]["spoken_answers"] is False


def test_status_reports_full_capabilities_when_configured(full_client: TestClient):
    body = full_client.get("/status").json()

    assert body["capabilities"]["dense_retrieval"] is True
    assert body["capabilities"]["reranking"] is True
    assert body["capabilities"]["voice_queries"] is True
    assert len(body["available_conditions"]) == 4
    # False because this fixture configures no rag backend, not because none exists.
    assert body["capabilities"]["answer_generation"] is False


def test_reindex_is_incremental(bm25_client: TestClient):
    first = bm25_client.post("/index").json()
    second = bm25_client.post("/index").json()

    assert first["unchanged"] == 2  # already indexed during build_state
    assert second["indexed"] == 0
    assert second["unchanged"] == 2


def test_reindex_picks_up_a_new_document(bm25_client: TestClient, corpus: Path):
    (corpus / "tcp.txt").write_text("TCP uses a sliding window.", encoding="utf-8")

    report = bm25_client.post("/index").json()

    assert report["indexed"] == 1
    assert bm25_client.get("/status").json()["documents"] == 3
    body = bm25_client.post("/search", json={"query": "sliding window"}).json()
    assert body["hits"][0]["filename"] == "tcp.txt"


def test_reindex_without_roots_is_rejected(tmp_path: Path):
    state = build_state(AppConfig(), store=ChunkStore(), load_models=False)
    with TestClient(create_app(state=state)) as client:
        response = client.post("/index")

    assert response.status_code == 400
    assert "roots" in response.json()["detail"]


def test_transcribe_unavailable_without_asr_backend(bm25_client: TestClient):
    response = bm25_client.post(
        "/transcribe", files={"audio": ("q.wav", b"fake audio", "audio/wav")}
    )

    assert response.status_code == 503
    assert "no ASR backend" in response.json()["detail"]


def test_transcribe_returns_text_when_configured(full_client: TestClient):
    response = full_client.post(
        "/transcribe", files={"audio": ("q.wav", b"fake audio", "audio/wav")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "find my notes"
    assert body["model_name"] == "test/scripted"


def test_uploaded_audio_is_not_retained(full_client: TestClient, transcriber):
    """§14: recordings are transient — the temp file must be gone after transcription."""
    full_client.post("/transcribe", files={"audio": ("q.wav", b"fake audio", "audio/wav")})

    assert transcriber.calls
    assert not Path(transcriber.calls[-1]).exists()


def test_answer_is_null_without_a_rag_backend(bm25_client: TestClient):
    body = bm25_client.post(
        "/search", json={"query": "deadlock", "generate_answer": True}
    ).json()

    assert body["hits"]
    assert body["answer"] is None
    assert body["answer_citations"] == []


def test_answer_generated_when_backend_configured(corpus: Path):
    from voicefind.rag.answer_generator import GroundedAnswerGenerator

    class StubBackend:
        model_name = "test/stub-llm"

        def complete(self, system, user, max_tokens):
            return "Deadlock needs circular wait [1]."

    state = build_state(
        config_for(corpus),
        store=ChunkStore(),
        load_models=False,
        answer_generator=GroundedAnswerGenerator(StubBackend()),
    )
    with TestClient(create_app(state=state)) as client:
        assert client.get("/status").json()["capabilities"]["answer_generation"] is True

        body = client.post(
            "/search", json={"query": "deadlock circular wait", "generate_answer": True}
        ).json()

    assert "circular wait" in body["answer"]
    assert body["answer_citations"]
    assert body["answer_model"] == "test/stub-llm"


def test_answer_omitted_unless_requested(corpus: Path):
    from voicefind.rag.answer_generator import GroundedAnswerGenerator

    class StubBackend:
        model_name = "test/stub-llm"

        def complete(self, system, user, max_tokens):
            return "An answer."

    state = build_state(
        config_for(corpus),
        store=ChunkStore(),
        load_models=False,
        answer_generator=GroundedAnswerGenerator(StubBackend()),
    )
    with TestClient(create_app(state=state)) as client:
        body = client.post("/search", json={"query": "deadlock"}).json()

    assert body["answer"] is None


def test_search_survives_a_failing_answer_backend(corpus: Path):
    """§1: retrieval must not be taken down by an optional component."""
    from voicefind.rag.answer_generator import GroundedAnswerGenerator

    class BrokenBackend:
        model_name = "test/broken"

        def complete(self, system, user, max_tokens):
            raise RuntimeError("model crashed")

    state = build_state(
        config_for(corpus),
        store=ChunkStore(),
        load_models=False,
        answer_generator=GroundedAnswerGenerator(BrokenBackend()),
    )
    with TestClient(create_app(state=state)) as client:
        response = client.post(
            "/search", json={"query": "deadlock", "generate_answer": True}
        )

    assert response.status_code == 200
    assert response.json()["hits"]
    assert response.json()["answer"] is None


def test_speak_unavailable_without_tts_backend(bm25_client: TestClient):
    response = bm25_client.post("/speak", json={"text": "hello"})

    assert response.status_code == 503
    assert "no TTS backend" in response.json()["detail"]


@pytest.mark.skipif(sys.platform != "win32", reason="SAPI is Windows-only")
def test_speak_returns_wav_audio(corpus: Path):
    from voicefind.rag.tts import SapiTTS

    state = build_state(
        config_for(corpus), store=ChunkStore(), load_models=False, tts=SapiTTS()
    )
    with TestClient(create_app(state=state)) as client:
        assert client.get("/status").json()["capabilities"]["spoken_answers"] is True
        response = client.post("/speak", json={"text": "Deadlock requires circular wait."})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"


def test_retrieval_side_does_not_import_rag():
    """§4's module boundary rule, asserted by parsing real imports rather than grepping text
    (a docstring mentioning `voicefind.rag` is not an import).

    `api/` is deliberately NOT guarded: it is the composition layer and is supposed to wire
    retrieval and rag together. `pipeline/` IS guarded — §3 permits query_pipeline to call rag,
    but this implementation composes answers at the API layer instead, keeping the search path
    free of any answer-generation dependency (§1).
    """
    import ast

    import voicefind

    package_root = Path(voicefind.__file__).parent
    guarded = ["retrieval", "indexing", "ingestion", "chunking", "pipeline"]

    offenders: list[str] = []
    for subpackage in guarded:
        for source_file in (package_root / subpackage).rglob("*.py"):
            tree = ast.parse(source_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(name.startswith("voicefind.rag") for name in names):
                    offenders.append(f"{source_file.relative_to(package_root)}:{node.lineno}")

    assert offenders == [], f"modules importing voicefind.rag: {offenders}"
