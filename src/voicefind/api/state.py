"""Shared application state for the API (ARCHITECTURE.md §4, §12, §14).

Holds the store, indexes and pipeline, and resolves which optional backends exist. The key rule
(§1): search must work when no embedder, reranker, ASR, RAG or TTS backend is configured —
absence disables a capability, it never breaks retrieval and never silently substitutes a cloud
service (§14).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from voicefind.asr.whisper_transcriber import SampleTranscriber, Transcriber, WhisperTranscriber
from voicefind.chunking.sliding_window import SlidingWindowChunker
from voicefind.common.config import AppConfig
from voicefind.indexing.embedder import Embedder, SentenceTransformerEmbedder
from voicefind.indexing.store import ChunkStore
from voicefind.pipeline.index_pipeline import IndexReport, default_loaders, index_corpus
from voicefind.pipeline.query_pipeline import Condition, PoolSizes, QueryPipeline
from voicefind.rag.answer_generator import AnswerGenerator, NullAnswerGenerator, build_answer_generator
from voicefind.rag.tts import NullTTS, TextToSpeech, build_tts
from voicefind.retrieval.base import Reranker
from voicefind.retrieval.reranker import CrossEncoderReranker, SentenceTransformerCrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class Capabilities:
    """What this deployment can actually do, surfaced so the UI can degrade gracefully."""

    dense_retrieval: bool = False
    reranking: bool = False
    voice_queries: bool = False
    live_transcription: bool = False
    answer_generation: bool = False
    spoken_answers: bool = False

    def as_dict(self) -> dict:
        return {
            "dense_retrieval": self.dense_retrieval,
            "reranking": self.reranking,
            "voice_queries": self.voice_queries,
            "live_transcription": self.live_transcription,
            "answer_generation": self.answer_generation,
            "spoken_answers": self.spoken_answers,
        }


@dataclass
class AppState:
    config: AppConfig
    store: ChunkStore
    pipeline: QueryPipeline | None = None
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    transcriber: Transcriber | None = None
    # Fast model for live partial captions only; the final transcript always comes from
    # `transcriber`, which is also the model the evaluation measures.
    preview_transcriber: SampleTranscriber | None = None
    answer_generator: AnswerGenerator | None = None
    tts: TextToSpeech | None = None
    last_index_report: IndexReport | None = None
    capabilities: Capabilities = field(default_factory=Capabilities)

    def reindex(self) -> IndexReport:
        bundle, report = index_corpus(
            self.config.ingestion.roots,
            self.store,
            chunker=SlidingWindowChunker(
                chunk_size_words=self.config.chunking.chunk_size_words,
                chunk_overlap_words=self.config.chunking.chunk_overlap_words,
            ),
            loaders=default_loaders(self.config.ingestion.pdf_min_chars_per_page),
            embedder=self.embedder,
        )
        self.pipeline = QueryPipeline(
            bundle,
            embedder=self.embedder,
            reranker=self.reranker,
            rrf_k=self.config.retrieval.rrf_k,
            pools=PoolSizes(
                retrieval=self.config.retrieval.retrieval_pool_size,
                rerank=self.config.retrieval.rerank_pool_size,
                top_k=self.config.retrieval.top_k,
            ),
        )
        self.last_index_report = report
        return report

    def available_conditions(self) -> list[Condition]:
        return self.pipeline.available_conditions() if self.pipeline else []

    def close(self) -> None:
        self.store.close()


def build_state(
    config: AppConfig,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    transcriber: Transcriber | None = None,
    preview_transcriber: SampleTranscriber | None = None,
    answer_generator: AnswerGenerator | None = None,
    tts: TextToSpeech | None = None,
    store: ChunkStore | None = None,
    load_models: bool = True,
) -> AppState:
    """Assemble application state, tolerating every optional component being absent.

    `load_models=False` keeps this fully offline (used by tests and by anyone running the
    BM25-only configuration).
    """
    if embedder is None and load_models:
        embedder = SentenceTransformerEmbedder(config.retrieval.embedding_model)
    if reranker is None and load_models:
        reranker = CrossEncoderReranker(
            SentenceTransformerCrossEncoder(config.retrieval.cross_encoder_model)
        )
    if transcriber is None and load_models:
        transcriber = WhisperTranscriber(config.asr.model)
    if preview_transcriber is None and load_models:
        # Greedy decoding: partial captions favour latency over accuracy.
        preview_transcriber = WhisperTranscriber(config.asr.preview_model, beam_size=1)

    # Both default to their Null implementations unless config names a backend (§12). An unknown
    # backend name raises rather than silently degrading.
    if answer_generator is None:
        answer_generator = build_answer_generator(
            config.rag.backend,
            config.rag.model_path,
            config.rag.max_passages,
            assistant_name=config.rag.assistant_name,
        )
    if tts is None:
        tts = build_tts(config.tts.backend, config.tts.rate, config.tts.voice)

    state = AppState(
        config=config,
        store=store or ChunkStore(_resolve_db(config)),
        embedder=embedder,
        reranker=reranker,
        transcriber=transcriber,
        preview_transcriber=preview_transcriber,
        answer_generator=answer_generator,
        tts=tts,
        capabilities=Capabilities(
            dense_retrieval=embedder is not None,
            reranking=reranker is not None,
            voice_queries=transcriber is not None,
            live_transcription=(
                preview_transcriber is not None
                and hasattr(transcriber, "transcribe_samples")
            ),
            answer_generation=not isinstance(answer_generator, NullAnswerGenerator),
            spoken_answers=not isinstance(tts, NullTTS),
        ),
    )
    state.reindex()
    return state


def _resolve_db(config: AppConfig) -> str:
    path = Path(config.paths.store_db)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)
