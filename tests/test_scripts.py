"""Smoke tests for the command-line entry points, run as real subprocesses so the shipped
invocation path (sys.path setup, argparse, exit codes) is what gets exercised."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_INDEX = REPO_ROOT / "scripts" / "build_index.py"


def run(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=300,
    )


def write_config(path: Path, roots: list[str], data_dir: Path) -> Path:
    index_dir = data_dir / "index"
    path.write_text(
        "logging:\n  level: WARNING\n"
        f"paths:\n"
        f"  data_dir: {data_dir.as_posix()}\n"
        f"  index_dir: {index_dir.as_posix()}\n"
        f"  store_db: {(index_dir / 'store.sqlite3').as_posix()}\n"
        f"  bm25_index: {(index_dir / 'bm25.json').as_posix()}\n"
        "ingestion:\n  roots:\n"
        + "".join(f"    - {root}\n" for root in roots)
        + "chunking:\n  chunk_size_words: 12\n  chunk_overlap_words: 3\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "deadlock.txt").write_text(
        "Deadlock needs circular wait and mutual exclusion.", encoding="utf-8"
    )
    (root / "paging.txt").write_text(
        "Paging maps virtual pages to frames via a page table.", encoding="utf-8"
    )
    return root


def test_build_index_help():
    result = run([str(BUILD_INDEX), "--help"])

    assert result.returncode == 0
    assert "Build or refresh the VoiceFind indexes" in result.stdout


def test_build_index_indexes_a_corpus(tmp_path: Path, corpus: Path):
    config = write_config(tmp_path / "config.yaml", [corpus.as_posix()], tmp_path / "data")

    result = run([str(BUILD_INDEX), "--config", str(config), "--no-dense"])

    assert result.returncode == 0, result.stderr
    assert "indexed 2" in result.stdout
    assert (tmp_path / "data" / "index" / "bm25.json").is_file()
    assert (tmp_path / "data" / "index" / "store.sqlite3").is_file()


def test_build_index_is_incremental_on_second_run(tmp_path: Path, corpus: Path):
    config = write_config(tmp_path / "config.yaml", [corpus.as_posix()], tmp_path / "data")
    run([str(BUILD_INDEX), "--config", str(config), "--no-dense"])

    result = run([str(BUILD_INDEX), "--config", str(config), "--no-dense"])

    assert "indexed 0" in result.stdout
    assert "unchanged 2" in result.stdout


def test_build_index_without_roots_fails_with_guidance(tmp_path: Path):
    config = write_config(tmp_path / "config.yaml", [], tmp_path / "data")

    result = run([str(BUILD_INDEX), "--config", str(config), "--no-dense"])

    assert result.returncode == 1
    assert "scanning is opt-in" in result.stderr


def test_eval_report_module_is_runnable():
    result = run(["-m", "eval.report", "--help"])

    assert result.returncode == 0
    assert "ablation run" in result.stdout


def test_eval_annotate_module_is_runnable():
    result = run(["-m", "eval.annotate", "--help"])

    assert result.returncode == 0
    assert "--qrels" in result.stdout


def test_api_module_is_runnable():
    result = run(["-m", "voicefind.api.main", "--help"])

    assert result.returncode == 0
    assert "bind address" in result.stdout
