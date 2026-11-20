import struct
import sys

import pytest

from voicefind.rag.tts import NullTTS, SapiTTS, build_tts

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="SAPI is Windows-only")


def test_null_is_the_default_backend():
    tts = build_tts("none")

    assert isinstance(tts, NullTTS)
    assert tts.synthesize("anything") == b""


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="Unknown tts.backend"):
        build_tts("elevenlabs")


def test_no_cloud_backend_is_reachable():
    """§14: synthesis stays local; no configuration path reaches a network service."""
    for name in ("cloud", "azure", "polly", "http"):
        with pytest.raises(ValueError):
            build_tts(name)


def test_build_returns_sapi():
    assert isinstance(build_tts("sapi"), SapiTTS)


def test_blank_text_produces_no_audio():
    assert SapiTTS().synthesize("") == b""
    assert SapiTTS().synthesize("   ") == b""


def test_document_text_is_not_interpolated_into_the_script(tmp_path):
    """Answer text derives from document content, so it must never reach PowerShell as code."""
    tts = SapiTTS()
    script = tts._script(tmp_path / "answer.txt", tmp_path / "answer.wav")

    assert "Get-Content" in script
    assert "$text" in script
    assert "Speak($text)" in script


@windows_only
def test_sapi_is_available_on_windows():
    assert SapiTTS.is_available() is True


@windows_only
def test_sapi_produces_real_wav_audio():
    audio = SapiTTS().synthesize("Deadlock requires circular wait.")

    assert audio[:4] == b"RIFF"
    assert audio[8:12] == b"WAVE"
    assert len(audio) > 1000


@windows_only
def test_sapi_handles_text_with_shell_metacharacters():
    """A document containing quotes or PowerShell syntax must synthesize as literal text."""
    hostile = "Answer: '; Write-Output 'pwned'; $(1+1) \"quoted\" & | notes"

    audio = SapiTTS().synthesize(hostile)

    assert audio[:4] == b"RIFF"


@windows_only
def test_sapi_leaves_no_temporary_files_behind(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(tmp_path.iterdir())

    SapiTTS().synthesize("Transient audio only.")

    assert set(tmp_path.iterdir()) == before


@windows_only
def test_longer_text_produces_longer_audio():
    short = SapiTTS().synthesize("Short.")
    long = SapiTTS().synthesize(
        "Deadlock requires four conditions to hold simultaneously: mutual exclusion, "
        "hold and wait, no preemption, and circular wait."
    )

    assert len(long) > len(short)


def _wav_duration_seconds(audio: bytes) -> float:
    """Parse the RIFF header enough to sanity-check the audio is real."""
    channels, sample_rate, _byte_rate, _align, bits = struct.unpack_from("<HIIHH", audio, 22)
    data_index = audio.find(b"data")
    data_size = struct.unpack_from("<I", audio, data_index + 4)[0]
    return data_size / (sample_rate * channels * (bits // 8))


@windows_only
def test_synthesized_audio_has_plausible_duration():
    audio = SapiTTS().synthesize("Deadlock requires circular wait among processes.")

    assert 0.5 < _wav_duration_seconds(audio) < 20.0
