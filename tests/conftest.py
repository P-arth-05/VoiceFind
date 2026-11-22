"""Fixture builders. Sample documents are generated with the same libraries that read them,
so tests need no binary files checked into the repo."""

from __future__ import annotations

import os
import re
import zlib
from collections.abc import Sequence
from pathlib import Path

import docx
import numpy as np
import pymupdf
import pytest
from pptx import Presentation
from pptx.util import Inches

RUN_MODEL_TESTS = os.environ.get("VOICEFIND_RUN_MODEL_TESTS") == "1"

requires_model = pytest.mark.skipif(
    not RUN_MODEL_TESTS,
    reason="needs a real model download; set VOICEFIND_RUN_MODEL_TESTS=1 to run",
)


class HashingEmbedder:
    """Deterministic offline stand-in for a sentence-transformer. Hashes tokens into buckets so
    cosine similarity tracks term overlap — enough for ranking behavior to be meaningful in
    tests without downloading a model. Real-model behavior is covered separately by the
    `requires_model` tests."""

    def __init__(self, dimension: int = 32, model_name: str = "test/hashing-embedder") -> None:
        self.dimension = dimension
        self.model_name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                # crc32, not hash(): str hashing is salted per process, so hash() would make
                # these vectors differ between runs.
                bucket = zlib.crc32(token.encode("utf-8")) % self.dimension
                vectors[row, bucket] += 1.0
        return vectors


class OverlapCrossEncoder:
    """Deterministic offline stand-in for a cross-encoder. Scores a (query, passage) pair by
    fraction of query terms present in the passage, so reranking behavior is meaningful in tests
    without a model download. Real-model behavior is covered by `requires_model` tests."""

    model_name = "test/overlap-cross-encoder"

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores = []
        for query, passage in pairs:
            query_terms = set(re.findall(r"\w+", query.lower()))
            passage_terms = set(re.findall(r"\w+", passage.lower()))
            if not query_terms:
                scores.append(0.0)
            else:
                scores.append(len(query_terms & passage_terms) / len(query_terms))
        return scores


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def cross_encoder() -> OverlapCrossEncoder:
    return OverlapCrossEncoder()


class ScriptedTranscriber:
    """Offline stand-in for Whisper: returns a canned transcript, optionally differing from what
    was 'spoken' so ASR-error handling can be tested without a model."""

    def __init__(self, transcript: str = "find my notes", model_name: str = "test/scripted"):
        self.transcript = transcript
        self.model_name = model_name
        self.calls: list[str] = []

    def transcribe(self, audio_path):
        from voicefind.common.types import ASRResult

        self.calls.append(str(audio_path))
        return ASRResult(
            text=self.transcript,
            segments=[{"start": 0.0, "end": 1.0, "text": self.transcript}],
            model_name=self.model_name,
        )

    def transcribe_samples(self, samples):
        """In-memory variant; records how much audio it was given so tests can check that
        live sessions pass the whole buffer."""
        from voicefind.common.types import ASRResult

        self.calls.append(f"samples:{len(samples)}")
        return ASRResult(text=self.transcript, segments=[], model_name=self.model_name)


@pytest.fixture
def transcriber() -> ScriptedTranscriber:
    return ScriptedTranscriber()


@pytest.fixture
def speak(tmp_path: Path):
    """Synthesize real speech to a WAV using Windows SAPI, for verifying the ASR path against
    actual audio. Test-only: this does not preempt the M14 TTS backend decision."""
    import subprocess

    def _speak(text: str, name: str = "speech.wav") -> Path:
        target = tmp_path / name
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{target}'); "
            f"$s.Speak('{text}'); "
            "$s.Dispose()"
        )
        try:
            result = subprocess.run(
                ["powershell.exe", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                capture_output=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError) as error:
            pytest.skip(f"speech synthesis unavailable: {error}")
        if result.returncode != 0 or not target.is_file():
            pytest.skip("speech synthesis unavailable on this platform")
        return target

    return _speak


@pytest.fixture
def make_pdf():
    def _make(path: Path, pages: list[str]) -> Path:
        document = pymupdf.open()
        for body in pages:
            page = document.new_page()
            if body:
                page.insert_text((72, 72), body)
        document.save(str(path))
        document.close()
        return path

    return _make


@pytest.fixture
def make_docx():
    def _make(path: Path, paragraphs: list[str]) -> Path:
        document = docx.Document()
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
        document.save(str(path))
        return path

    return _make


@pytest.fixture
def make_pptx():
    def _make(path: Path, slides: list[str]) -> Path:
        presentation = Presentation()
        blank = presentation.slide_layouts[6]
        for body in slides:
            slide = presentation.slides.add_slide(blank)
            box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
            box.text_frame.text = body
        presentation.save(str(path))
        return path

    return _make
