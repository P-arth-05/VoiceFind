"""Config system (M0, ARCHITECTURE.md §3/§13). Loads configs/*.yaml into typed, nested
dataclasses. Each future milestone adds its own config section/dataclass here as it needs one
(e.g. chunking, retrieval) rather than this module anticipating fields nothing reads yet."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass
class LoggingConfig:
    level: str = "INFO"


@dataclass
class PathsConfig:
    data_dir: str = "data"
    index_dir: str = "data/index"
    audio_cache_dir: str = "data/audio_cache"
    store_db: str = "data/index/store.sqlite3"
    bm25_index: str = "data/index/bm25.json"


@dataclass
class IngestionConfig:
    roots: list[str] = field(default_factory=list)
    pdf_min_chars_per_page: int = 32


@dataclass
class ChunkingConfig:
    # Words, not model tokens — see src/voicefind/chunking/sliding_window.py for why.
    chunk_size_words: int = 220
    chunk_overlap_words: int = 40


@dataclass
class RetrievalConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    # §16: 50-100 candidates per retriever -> fuse -> rerank ~20 -> display ~10.
    retrieval_pool_size: int = 100
    rerank_pool_size: int = 20
    top_k: int = 10
    # Filters stay off by default and must not be mixed into the four primary ablation
    # conditions (ARCHITECTURE.md §6).
    filters_enabled: bool = False


@dataclass
class AsrConfig:
    # The final transcript — the one searched and evaluated — always comes from `model`.
    model: str = "small.en"
    # Live partial captions only; a faster model so words appear while the user speaks.
    preview_model: str = "tiny.en"
    # Live sessions are capped so an open microphone cannot buffer audio indefinitely.
    max_live_seconds: int = 60


@dataclass
class RagConfig:
    """Answer generation. Local-only by design: there is no cloud backend (§14)."""

    backend: str = "none"  # none | llama_cpp
    model_path: str | None = None  # local GGUF file; never downloaded automatically
    max_passages: int = 5
    assistant_name: str = "Jarvis"


@dataclass
class TtsConfig:
    backend: str = "none"  # none | sapi
    rate: int = 0
    voice: str | None = None


@dataclass
class AppConfig:
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load an AppConfig from a YAML file, falling back to defaults for a missing file or
    missing keys within it. Unknown top-level keys in the file are ignored rather than erroring,
    since future milestones will add their own sections to the same file independently."""
    path = Path(path)
    raw: dict = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    return AppConfig(
        logging=_build(LoggingConfig, raw.get("logging", {})),
        paths=_build(PathsConfig, raw.get("paths", {})),
        ingestion=_build(IngestionConfig, raw.get("ingestion", {})),
        chunking=_build(ChunkingConfig, raw.get("chunking", {})),
        retrieval=_build(RetrievalConfig, raw.get("retrieval", {})),
        asr=_build(AsrConfig, raw.get("asr", {})),
        rag=_build(RagConfig, raw.get("rag", {})),
        tts=_build(TtsConfig, raw.get("tts", {})),
    )


def _build(cls: type, raw: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})
