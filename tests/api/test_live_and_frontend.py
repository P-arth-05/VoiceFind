"""M18 API additions: live transcription WebSocket, /answer, and serving the React build."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voicefind.api.main import create_app
from voicefind.api.routes_live import pcm16_to_float
from voicefind.api.state import build_state
from voicefind.asr.whisper_transcriber import SAMPLE_RATE
from voicefind.common.config import (
    AppConfig,
    AsrConfig,
    ChunkingConfig,
    IngestionConfig,
    RetrievalConfig,
)
from voicefind.indexing.store import ChunkStore
from voicefind.rag.answer_generator import NO_ANSWER, GroundedAnswerGenerator

from tests.conftest import ScriptedTranscriber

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


def config_for(corpus: Path, max_live_seconds: int = 60) -> AppConfig:
    return AppConfig(
        ingestion=IngestionConfig(roots=[str(corpus)]),
        chunking=ChunkingConfig(chunk_size_words=12, chunk_overlap_words=3),
        retrieval=RetrievalConfig(retrieval_pool_size=20, rerank_pool_size=10, top_k=5),
        asr=AsrConfig(max_live_seconds=max_live_seconds),
    )


def make_client(corpus: Path, frontend_dir: Path | None = None, **kwargs) -> TestClient:
    config = config_for(corpus, kwargs.pop("max_live_seconds", 60))
    state = build_state(config, store=ChunkStore(), load_models=False, **kwargs)
    return TestClient(create_app(state=state, frontend_dir=frontend_dir))


def pcm(seconds: float) -> bytes:
    """Silence as little-endian int16 — content is irrelevant to the scripted transcribers."""
    return np.zeros(int(seconds * SAMPLE_RATE), dtype="<i2").tobytes()


# ---- PCM conversion ---------------------------------------------------------------------------


def test_pcm16_to_float_scales_to_unit_range():
    raw = np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes()

    samples = pcm16_to_float(raw)

    assert samples.dtype == np.float32
    assert samples.tolist() == pytest.approx([0.0, 0.5, -1.0, 32767 / 32768])


def test_pcm16_to_float_ignores_a_trailing_odd_byte():
    raw = np.array([16384], dtype="<i2").tobytes() + b"\x01"

    assert pcm16_to_float(raw).tolist() == pytest.approx([0.5])


# ---- live transcription -----------------------------------------------------------------------


def live_client(corpus: Path, **kwargs):
    preview = ScriptedTranscriber("find my", model_name="test/preview")
    final = ScriptedTranscriber("find my deadlock notes", model_name="test/final")
    client = make_client(corpus, transcriber=final, preview_transcriber=preview, **kwargs)
    return client, preview, final


def test_live_session_streams_partials_then_a_final(corpus: Path):
    client, preview, final = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["sample_rate"] == SAMPLE_RATE
        assert ready["preview_model"] == "test/preview"
        assert ready["final_model"] == "test/final"

        ws.send_bytes(pcm(1.0))
        partial = ws.receive_json()
        assert partial == {"type": "partial", "text": "find my", "seconds": 1.0}

        ws.send_text(json.dumps({"type": "stop"}))
        result = ws.receive_json()

    assert result["type"] == "final"
    assert result["text"] == "find my deadlock notes"
    assert result["model_name"] == "test/final"
    assert result["seconds"] == pytest.approx(1.0)
    assert result["reason"] == "stop"


def test_final_transcript_uses_the_whole_buffer_not_the_preview(corpus: Path):
    """The searched transcript must come from the final model over all the audio (§9)."""
    client, preview, final = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_bytes(pcm(0.8))
        ws.receive_json()
        ws.send_bytes(pcm(0.5))
        ws.send_text(json.dumps({"type": "stop"}))
        result = ws.receive_json()

    assert result["text"] == "find my deadlock notes"
    assert final.calls == [f"samples:{int(1.3 * SAMPLE_RATE)}"]


def test_partials_are_throttled_by_new_audio(corpus: Path):
    client, preview, _ = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        for _ in range(4):
            ws.send_bytes(pcm(0.1))  # 0.4 s total: below the preview step
        ws.send_text(json.dumps({"type": "stop"}))
        result = ws.receive_json()

    assert result["type"] == "final"
    assert preview.calls == []


def test_stop_without_audio_gives_an_empty_final(corpus: Path):
    client, _, final = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "stop"}))
        result = ws.receive_json()

    assert result["text"] == ""
    assert result["seconds"] == 0
    assert final.calls == []


def test_session_is_finalized_at_the_duration_cap(corpus: Path):
    client, _, final = live_client(corpus, max_live_seconds=1)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_bytes(pcm(0.8))  # past the 0.7 s preview step, so a partial is sent
        assert ws.receive_json()["type"] == "partial"
        ws.send_bytes(pcm(0.5))  # crosses the 1 s cap
        result = ws.receive_json()

    assert result["type"] == "final"
    assert result["reason"] == "limit"
    assert result["seconds"] == pytest.approx(1.0)
    assert final.calls == [f"samples:{SAMPLE_RATE}"]


def test_cancel_closes_without_transcribing(corpus: Path):
    client, _, final = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_bytes(pcm(0.2))
        ws.send_text(json.dumps({"type": "cancel"}))

    assert final.calls == []


def test_unknown_text_messages_are_ignored(corpus: Path):
    client, _, _ = live_client(corpus)
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_text("not json")
        ws.send_text(json.dumps({"type": "something-else"}))
        ws.send_text(json.dumps({"type": "stop"}))
        assert ws.receive_json()["type"] == "final"


def test_live_transcription_unavailable_without_asr(corpus: Path):
    with make_client(corpus) as client, client.websocket_connect("/ws/transcribe") as ws:
        message = ws.receive_json()

    assert message["type"] == "error"
    assert "unavailable" in message["message"]


def test_failing_transcriber_reports_an_error_instead_of_hanging(corpus: Path):
    class Broken(ScriptedTranscriber):
        def transcribe_samples(self, samples):
            raise RuntimeError("model crashed")

    client = make_client(
        corpus,
        transcriber=Broken(),
        preview_transcriber=ScriptedTranscriber(),
    )
    with client, client.websocket_connect("/ws/transcribe") as ws:
        ws.receive_json()
        ws.send_bytes(pcm(0.2))
        ws.send_text(json.dumps({"type": "stop"}))
        message = ws.receive_json()

    assert message == {"type": "error", "message": "Transcription failed"}


def test_status_reports_live_transcription_capability(corpus: Path):
    client, _, _ = live_client(corpus)
    with client:
        assert client.get("/status").json()["capabilities"]["live_transcription"] is True

    with make_client(corpus) as plain:
        assert plain.get("/status").json()["capabilities"]["live_transcription"] is False


# ---- /answer ----------------------------------------------------------------------------------


class StubBackend:
    model_name = "test/stub-llm"

    def __init__(self, reply: str = "Deadlock needs circular wait [1]."):
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system, user, max_tokens):
        self.prompts.append(user)
        return self.reply


def answer_client(corpus: Path, backend: StubBackend) -> TestClient:
    return make_client(
        corpus,
        answer_generator=GroundedAnswerGenerator(backend, assistant_name="Jarvis"),
    )


def chunk_ids(client: TestClient, query: str) -> list[str]:
    hits = client.post("/search", json={"query": query}).json()["hits"]
    return [hit["supporting_passage"]["chunk_id"] for hit in hits]


def test_answer_over_given_passages(corpus: Path):
    backend = StubBackend()
    with answer_client(corpus, backend) as client:
        ids = chunk_ids(client, "deadlock circular wait")
        body = client.post("/answer", json={"query": "what causes deadlock", "chunk_ids": ids}).json()

    assert "circular wait" in body["answer"]
    assert body["citations"] == ids
    assert body["model"] == "test/stub-llm"
    assert body["refused"] is False
    assert "Deadlock needs circular wait" in backend.prompts[0]


def test_answer_flags_an_uncited_reply_as_ungrounded(corpus: Path):
    with answer_client(corpus, StubBackend(reply="Deadlocks need four conditions.")) as client:
        ids = chunk_ids(client, "deadlock")
        body = client.post("/answer", json={"query": "deadlock", "chunk_ids": ids}).json()

    assert body["grounded"] is False
    assert body["answer"] == "Deadlocks need four conditions."  # returned, but flagged


def test_search_withholds_an_ungrounded_answer_from_the_fallback_ui(corpus: Path):
    """/search feeds the Streamlit fallback, which cannot caveat an answer — so none is shown."""
    with answer_client(corpus, StubBackend(reply="Deadlocks need four conditions.")) as client:
        body = client.post("/search", json={"query": "deadlock", "generate_answer": True}).json()

    assert body["hits"]
    assert body["answer"] is None


def test_answer_reports_a_refusal(corpus: Path):
    with answer_client(corpus, StubBackend(reply=NO_ANSWER)) as client:
        ids = chunk_ids(client, "deadlock")
        body = client.post("/answer", json={"query": "who won the cup", "chunk_ids": ids}).json()

    assert body["refused"] is True


def test_answer_unavailable_without_a_model(corpus: Path):
    with make_client(corpus) as client:
        response = client.post("/answer", json={"query": "q", "chunk_ids": ["x"]})

    assert response.status_code == 503


def test_answer_with_unknown_passages_is_404(corpus: Path):
    with answer_client(corpus, StubBackend()) as client:
        response = client.post("/answer", json={"query": "q", "chunk_ids": ["no-such-chunk"]})

    assert response.status_code == 404


def test_answer_requires_at_least_one_passage(corpus: Path):
    with answer_client(corpus, StubBackend()) as client:
        response = client.post("/answer", json={"query": "q", "chunk_ids": []})

    assert response.status_code == 422


# ---- serving the React build ------------------------------------------------------------------


def test_built_frontend_is_served_at_app(corpus: Path, tmp_path: Path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>Jarvis</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('jarvis')", encoding="utf-8")

    with make_client(corpus, frontend_dir=dist) as client:
        index = client.get("/app/")
        asset = client.get("/app/assets/app.js")
        root = client.get("/", follow_redirects=False)

    assert index.status_code == 200 and "Jarvis" in index.text
    assert asset.status_code == 200
    assert root.status_code in (302, 307)
    assert root.headers["location"] == "/app/"


def test_api_works_when_the_frontend_is_not_built(corpus: Path, tmp_path: Path):
    """Streamlit is the fallback: the API must not depend on the React build existing."""
    with make_client(corpus, frontend_dir=tmp_path / "missing") as client:
        root = client.get("/")
        app_page = client.get("/app/")
        search = client.post("/search", json={"query": "deadlock"})

    assert root.status_code == 200
    assert "Streamlit" in root.json()["frontend"]
    assert app_page.status_code == 404
    assert search.status_code == 200 and search.json()["hits"]
