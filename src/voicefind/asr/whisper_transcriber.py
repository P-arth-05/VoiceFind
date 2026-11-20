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

from voicefind.common.types import ASRResult

DEFAULT_MODEL_NAME = "small.en"

logger = logging.getLogger(__name__)


class Transcriber(Protocol):
    model_name: str

    def transcribe(self, audio_path: str | Path) -> ASRResult: ...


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
    ) -> None:
        self.model_name = model_name
        self.beam_size = beam_size
        self._device = device
        self._compute_type = compute_type
        self._model = None

    def transcribe(self, audio_path: str | Path) -> ASRResult:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"No audio file at {path}")

        segments, _info = self._ensure_model().transcribe(str(path), beam_size=self.beam_size)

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
        logger.debug("Transcribed %s into %d segment(s)", path.name, len(collected))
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
