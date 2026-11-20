"""Shared fixture: a real VoiceFind API on a loopback port."""

from pathlib import Path

import pytest

from voicefind.api.main import create_app
from voicefind.api.state import build_state
from voicefind.common.config import AppConfig, ChunkingConfig, IngestionConfig, RetrievalConfig
from voicefind.indexing.store import ChunkStore
from voicefind.ui.client import VoiceFindClient

CORPUS = {
    "deadlock.txt": "Deadlock needs circular wait and mutual exclusion to happen.",
    "paging.txt": "Paging maps virtual pages to frames and raises page faults.",
}


@pytest.fixture
def api(tmp_path: Path):
    """Run the real API on a loopback port and hand back its base URL.

    A live server rather than an in-process transport: `httpx.ASGITransport` is async-only, and
    this also exercises the genuine HTTP path the UI will use.
    """
    import socket
    import threading
    import time

    import uvicorn

    corpus = tmp_path / "docs"
    corpus.mkdir()
    for name, text in CORPUS.items():
        (corpus / name).write_text(text, encoding="utf-8")

    config = AppConfig(
        ingestion=IngestionConfig(roots=[str(corpus)]),
        chunking=ChunkingConfig(chunk_size_words=12, chunk_overlap_words=3),
        retrieval=RetrievalConfig(retrieval_pool_size=20, rerank_pool_size=10, top_k=5),
    )
    state = build_state(config, store=ChunkStore(), load_models=False)

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(create_app(state=state), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        server.should_exit = True
        pytest.fail("API server did not start")

    yield ApiFixture(base_url=f"http://127.0.0.1:{port}", corpus=corpus)

    server.should_exit = True
    thread.join(timeout=15)


class ApiFixture:
    def __init__(self, base_url: str, corpus: Path):
        self.base_url = base_url
        self.corpus = corpus

    def client(self) -> VoiceFindClient:
        return VoiceFindClient(base_url=self.base_url, timeout=30.0)


