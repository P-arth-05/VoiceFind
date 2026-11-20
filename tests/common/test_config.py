from pathlib import Path

from voicefind.common.config import AppConfig, load_config


def test_load_config_defaults_when_file_missing(tmp_path: Path):
    cfg = load_config(tmp_path / "does_not_exist.yaml")

    assert isinstance(cfg, AppConfig)
    assert cfg.logging.level == "INFO"
    assert cfg.paths.data_dir == "data"
    assert cfg.paths.index_dir == "data/index"
    assert cfg.paths.audio_cache_dir == "data/audio_cache"


def test_load_config_overrides_from_file(tmp_path: Path):
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "logging:\n  level: DEBUG\npaths:\n  data_dir: custom_data\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)

    assert cfg.logging.level == "DEBUG"
    assert cfg.paths.data_dir == "custom_data"
    assert cfg.paths.index_dir == "data/index"  # unspecified key keeps its default


def test_load_config_ignores_unknown_keys(tmp_path: Path):
    cfg_file = tmp_path / "with_extra.yaml"
    cfg_file.write_text(
        "logging:\n  level: INFO\n  unknown_field: oops\nsome_future_section:\n  x: 1\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)  # must not raise

    assert cfg.logging.level == "INFO"


def test_default_config_file_loads(tmp_path: Path):
    # configs/default.yaml, as checked into the repo, must itself load cleanly.
    cfg = load_config(Path("configs/default.yaml"))

    assert cfg.logging.level == "INFO"
    assert cfg.paths.data_dir == "data"
    assert cfg.ingestion.roots == []
    assert cfg.ingestion.pdf_min_chars_per_page == 32
    assert cfg.chunking.chunk_size_words == 220
    assert cfg.chunking.chunk_overlap_words == 40
    assert cfg.retrieval.rrf_k == 60
    assert cfg.retrieval.filters_enabled is False
    assert cfg.retrieval.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.retrieval.cross_encoder_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_retrieval_section_overrides(tmp_path: Path):
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "retrieval:\n  rrf_k: 10\n  filters_enabled: true\n", encoding="utf-8"
    )

    cfg = load_config(cfg_file)

    assert cfg.retrieval.rrf_k == 10
    assert cfg.retrieval.filters_enabled is True


def test_ingestion_and_chunking_sections_override(tmp_path: Path):
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "ingestion:\n"
        "  roots:\n"
        "    - /docs\n"
        "  pdf_min_chars_per_page: 8\n"
        "chunking:\n"
        "  chunk_size_words: 100\n"
        "  chunk_overlap_words: 25\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)

    assert cfg.ingestion.roots == ["/docs"]
    assert cfg.ingestion.pdf_min_chars_per_page == 8
    assert cfg.chunking.chunk_size_words == 100
    assert cfg.chunking.chunk_overlap_words == 25
