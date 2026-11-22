"""Whisper ASR via faster-whisper (ARCHITECTURE.md §5, §16).

Produces the `asr_transcript` only. It never touches `typed_text` or `reference_transcript`:
those three fields stay separate for the whole life of the dataset, because an ASR error changes
the *effective query* rather than adding noise to a fixed one (§10), and WER needs a human
reference to measure against (§15).

Privacy (§14): audio stays local, nothing is uploaded, and the caller decides whether a recording
is retained at all — `transcribe` never writes to or deletes the file it reads.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from voicefind.common.types import ASRResult

DEFAULT_MODEL_NAME = "small.en"

logger = logging.getLogger(__name__)


SAMPLE_RATE = 16_000
PREVIEW_MODEL_NAME = "tiny.en"


class Transcriber(Protocol):
    model_name: str

    def transcribe(self, audio_path: str | Path) -> ASRResult: ...


class SampleTranscriber(Protocol):
    """In-memory transcription, for live audio that should never touch disk."""

    model_name: str

    def transcribe_samples(self, samples: np.ndarray) -> ASRResult: ...


class WhisperTranscriber:
    """Lazy-loading wrapper: no model is fetched until the first `transcribe` call.

    `small.en` is the default per §16 — `base` is faster but noisier, and since ASR error impact
    is itself the research question, the default should have a realistic error profile rather
    than an artificially good or bad one.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> None:
        self.model_name = model_name
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._device = device
        self._compute_type = compute_type
        self._model = None

    def transcribe(self, audio_path: str | Path) -> ASRResult:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"No audio file at {path}")
        logger.debug("Transcribing %s", path.name)
        return self._run(str(path))

    def transcribe_samples(self, samples: np.ndarray) -> ASRResult:
        """Transcribe in-memory mono float32 audio at 16 kHz. Used by live transcription, so
        streamed audio is never written to disk (§14)."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return ASRResult(text="", segments=[], model_name=self.model_name)
        return self._run(audio)

    def _run(self, audio) -> ASRResult:
        # The voice-activity filter drops non-speech audio first. Without it Whisper hallucinates
        # on silence (classically transcribing it as "You"), which would then be searched.
        segments, _info = self._ensure_model().transcribe(
            audio, beam_size=self.beam_size, vad_filter=self.vad_filter
        )

        collected: list[dict] = []
        parts: list[str] = []
        for segment in segments:
            parts.append(segment.text)
            collected.append(
                {
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": segment.text,
                    # Mean token logprob, faster-whisper's per-segment confidence proxy.
                    "avg_logprob": float(getattr(segment, "avg_logprob", 0.0)),
                    "no_speech_prob": float(getattr(segment, "no_speech_prob", 0.0)),
                }
            )

        # Transcript text is query content: never logged above DEBUG (§14).
        logger.debug("Transcription produced %d segment(s)", len(collected))
        return ASRResult(
            text=_normalize_whitespace("".join(parts)),
            segments=collected,
            model_name=self.model_name,
        )

    def _ensure_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device=self._device, compute_type=self._compute_type
            )
        return self._model


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def transcribe_all(
    transcriber: Transcriber,
    audio_paths: Sequence[str | Path],
) -> list[ASRResult]:
    return [transcriber.transcribe(path) for path in audio_paths]
