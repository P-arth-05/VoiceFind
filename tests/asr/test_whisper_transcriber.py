from pathlib import Path

import pytest

from voicefind.asr.whisper_transcriber import (
    DEFAULT_MODEL_NAME,
    WhisperTranscriber,
    transcribe_all,
)
from voicefind.common.types import ASRResult, QueryRecord

from tests.conftest import requires_model


def test_default_model_matches_architecture_choice():
    assert DEFAULT_MODEL_NAME == "small.en"


def test_missing_audio_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        WhisperTranscriber().transcribe(tmp_path / "nope.wav")


def test_constructing_a_transcriber_loads_no_model():
    """Lazy loading: constructing must not trigger a download (§16 defaults, offline-friendly)."""
    transcriber = WhisperTranscriber()

    assert transcriber._model is None


def test_voice_activity_filter_is_on_by_default():
    """Without it Whisper transcribes silence as "You" (observed), which would then be searched."""
    calls = {}

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            calls.update(kwargs)
            return iter([]), None

    transcriber = WhisperTranscriber()
    transcriber._model = FakeModel()
    import numpy as np

    result = transcriber.transcribe_samples(np.zeros(16000, dtype=np.float32))

    assert calls["vad_filter"] is True
    assert result.text == ""


def test_transcribe_samples_skips_empty_audio():
    import numpy as np

    transcriber = WhisperTranscriber()

    assert transcriber.transcribe_samples(np.zeros(0, dtype=np.float32)).text == ""
    assert transcriber._model is None  # no model load for nothing


@requires_model
def test_real_whisper_returns_nothing_for_silence():
    import numpy as np

    result = WhisperTranscriber(model_name="tiny.en").transcribe_samples(np.zeros(48000, dtype=np.float32))

    assert result.text == ""


def test_scripted_transcriber_satisfies_the_protocol(transcriber, tmp_path: Path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"not really audio")

    result = transcriber.transcribe(audio)

    assert isinstance(result, ASRResult)
    assert result.text == "find my notes"
    assert result.model_name == "test/scripted"


def test_transcribe_all_processes_each_path(transcriber, tmp_path: Path):
    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.wav"
        path.write_bytes(b"x")
        paths.append(path)

    results = transcribe_all(transcriber, paths)

    assert len(results) == 3
    assert len(transcriber.calls) == 3


def test_asr_transcript_never_overwrites_typed_or_reference_text(transcriber, tmp_path: Path):
    """§10: the three text fields stay separate for the life of the dataset."""
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    record = QueryRecord(
        query_id="q1",
        intent_id="i1",
        typed_text="find my OS notes on deadlocks",
        audio_path=str(audio),
        reference_transcript="find my OS notes on deadlocks",
    )

    hypothesis = transcriber.transcribe(record.audio_path)
    record.asr_transcript = hypothesis.text
    record.asr_model = hypothesis.model_name

    assert record.typed_text == "find my OS notes on deadlocks"
    assert record.reference_transcript == "find my OS notes on deadlocks"
    assert record.asr_transcript == "find my notes"
    assert record.asr_transcript != record.reference_transcript


def test_transcription_does_not_modify_the_audio_file(transcriber, tmp_path: Path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"original bytes")
    before = audio.read_bytes()

    transcriber.transcribe(audio)

    assert audio.read_bytes() == before
    assert audio.exists()


@requires_model
def test_real_whisper_transcribes_synthesized_speech(speak):
    """Opt-in (VOICEFIND_RUN_MODEL_TESTS=1). Uses `tiny.en` for speed; the project default is
    `small.en`. Verifies the real decode+transcribe path, not just that the code runs."""
    audio = speak("find my operating systems notes on deadlocks")

    result = WhisperTranscriber(model_name="tiny.en").transcribe(audio)

    lowered = result.text.lower()
    assert "deadlock" in lowered
    assert "notes" in lowered
    assert result.model_name == "tiny.en"
    assert result.segments
    assert {"start", "end", "text", "avg_logprob", "no_speech_prob"} <= set(result.segments[0])


@requires_model
def test_real_whisper_leaves_audio_untouched(speak):
    audio = speak("paging and page faults", name="paging.wav")
    before = audio.read_bytes()

    WhisperTranscriber(model_name="tiny.en").transcribe(audio)

    assert audio.read_bytes() == before
