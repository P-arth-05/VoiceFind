"""Spoken answers (ARCHITECTURE.md §12, §14).

Backend decision (previously §18 item 2): **Windows SAPI**, driven through PowerShell's
System.Speech. Fully offline, no new dependencies, no audio leaves the machine.

Like answer generation, this is optional downstream output: if synthesis is unavailable or
fails, the text answer and the search results are unaffected (§1).
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

SYNTHESIS_TIMEOUT_SECONDS = 120


class TextToSpeech(Protocol):
    backend_name: str

    def synthesize(self, text: str) -> bytes:
        """Return WAV audio for `text`, or empty bytes if synthesis is unavailable."""
        ...


class NullTTS:
    """The default. Spoken output is simply absent rather than erroring (§12)."""

    backend_name = "none"

    def synthesize(self, text: str) -> bytes:
        return b""


class SapiTTS:
    """Windows SAPI via PowerShell.

    The text is passed through a temporary file rather than interpolated into the PowerShell
    command, so answer text (which derives from document content) can never be interpreted as
    script — a command-injection hazard if a document contained quotes or PowerShell syntax.
    """

    backend_name = "sapi"

    def __init__(self, rate: int = 0, voice: str | None = None) -> None:
        self.rate = rate
        self.voice = voice

    @staticmethod
    def is_available() -> bool:
        return sys.platform == "win32"

    def synthesize(self, text: str) -> bytes:
        if not text.strip():
            return b""
        if not self.is_available():
            logger.warning("SAPI synthesis requested on %s; unavailable", sys.platform)
            return b""

        work_dir = Path(tempfile.mkdtemp(prefix="voicefind-tts-"))
        text_file = work_dir / "answer.txt"
        wav_file = work_dir / "answer.wav"
        try:
            text_file.write_text(text, encoding="utf-8")
            script = self._script(text_file, wav_file)
            result = subprocess.run(
                ["powershell.exe", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                capture_output=True,
                timeout=SYNTHESIS_TIMEOUT_SECONDS,
            )
            if result.returncode != 0 or not wav_file.is_file():
                logger.warning("SAPI synthesis failed (exit %s)", result.returncode)
                return b""
            return wav_file.read_bytes()
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning("SAPI synthesis error: %s", type(error).__name__)
            return b""
        finally:
            # Synthesized audio is transient, like recorded audio (§14).
            for path in (text_file, wav_file):
                path.unlink(missing_ok=True)
            work_dir.rmdir()

    def _script(self, text_file: Path, wav_file: Path) -> str:
        parts = [
            "Add-Type -AssemblyName System.Speech",
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
            f"$s.Rate = {int(self.rate)}",
        ]
        if self.voice:
            # Still not interpolating free text: a voice name comes from config, not documents.
            parts.append(f"$s.SelectVoice('{self.voice}')")
        parts.extend(
            [
                f"$text = Get-Content -Raw -Encoding UTF8 '{text_file}'",
                f"$s.SetOutputToWaveFile('{wav_file}')",
                "$s.Speak($text)",
                "$s.Dispose()",
            ]
        )
        return "; ".join(parts)


def build_tts(backend_name: str, rate: int = 0, voice: str | None = None) -> TextToSpeech:
    """Config-driven selection (§12). Unknown names error rather than silently falling back."""
    if backend_name in ("none", "", None):
        return NullTTS()
    if backend_name == "sapi":
        return SapiTTS(rate=rate, voice=voice)
    raise ValueError(f"Unknown tts.backend {backend_name!r}; supported: 'none', 'sapi'")
