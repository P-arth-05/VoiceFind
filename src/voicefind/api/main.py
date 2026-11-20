"""FastAPI application (ARCHITECTURE.md §12, §14).

Binds to localhost only by default: this is a single-user local tool, so there is no auth, and
that assumption must stay explicit rather than leaking onto a network interface unnoticed (§14).

Note the import list: nothing here imports `voicefind.rag`. Retrieval is a complete product on
its own and the API must serve search with no answer-generation or TTS backend present (§1, §4).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from voicefind.api import routes_index, routes_query
from voicefind.api.state import AppState, build_state
from voicefind.common.config import AppConfig, load_config
from voicefind.common.logging import configure_logging

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

logger = logging.getLogger(__name__)


def create_app(state: AppState | None = None, config: AppConfig | None = None) -> FastAPI:
    """Build the app. Passing `state` lets tests (and BM25-only deployments) supply a fully
    offline configuration with no models loaded."""
    if state is None:
        resolved = config or load_config()
        configure_logging(resolved.logging)
        state = build_state(resolved)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.voicefind.close()

    app = FastAPI(
        title="VoiceFind",
        description="Local-first voice-driven hybrid retrieval over personal documents",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.voicefind = state
    app.include_router(routes_index.router, tags=["index"])
    app.include_router(routes_query.router, tags=["query"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    return app


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the VoiceFind API")
    parser.add_argument("--host", default=DEFAULT_HOST, help="bind address (default: localhost)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--config", default=None, help="path to a config YAML")
    args = parser.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "Binding to %s exposes this API beyond localhost. There is no authentication; "
            "document content would be reachable by anyone who can reach this port (§14).",
            args.host,
        )

    config = load_config(args.config) if args.config else load_config()
    uvicorn.run(create_app(config=config), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
