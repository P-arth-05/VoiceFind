import json
from pathlib import Path

import pytest

from eval.import_query_list import QueryListError, parse_query_list, select, to_rows
from eval.synthesize_spoken_queries import synthesize_and_transcribe

LIST = """
### 1\\. Direct file-name searches

* Find my resume.

### 2\\. Content-based searches

* Notes on deadlock.
* Something about TCP and UDP.

| Retrieval capability | Example query numbers |
| --- | --- |
| Exact filename matching | 1 |
"""


def test_queries_are_numbered_in_file_order_with_their_category():
    queries = parse_query_list(LIST)

    assert [(q.number, q.category_number, q.text) for q in queries] == [
        (1, 1, "Find my resume."),
        (2, 2, "Notes on deadlock."),
        (3, 2, "Something about TCP and UDP."),
    ]


def test_exclusions_keep_original_numbers_and_give_reasons():
    kept, dropped = select(parse_query_list(LIST), exclude_categories={1}, exclude_queries={3})

    assert [row["query_id"] for row in to_rows(kept)] == ["q002"]
    assert to_rows(kept)[0]["intent_id"] == "i002"
    assert [q.number for q, _ in dropped] == [1, 3]
    assert "out of scope" in dropped[0][1]


def test_a_query_before_any_heading_is_rejected():
    with pytest.raises(QueryListError):
        parse_query_list("* orphan query\n")


class FakeVoice:
    def __init__(self, voice: str):
        self.voice = voice

    def synthesize(self, text: str) -> bytes:
        return f"{self.voice}:{text}".encode()


class FakeResult:
    def __init__(self, text: str):
        self.text = text


class FakeTranscriber:
    model_name = "fake-asr"

    def __init__(self):
        self.calls = []

    def transcribe(self, path):
        self.calls.append(path)
        return FakeResult("notes on dead lock")


def write_queries(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_speech_is_synthesized_with_alternating_voices_and_exact_reference(tmp_path: Path):
    queries = tmp_path / "queries.jsonl"
    write_queries(queries, [
        {"query_id": "q002", "intent_id": "i002", "typed_text": "Notes on deadlock."},
        {"query_id": "q003", "intent_id": "i003", "typed_text": "TCP and UDP."},
    ])

    synthesize_and_transcribe(
        queries, tmp_path / "audio", ("A", "B"), Path("configs/default.yaml"),
        synthesizer_factory=FakeVoice, transcriber=FakeTranscriber(),
    )
    rows = [json.loads(line) for line in queries.read_text(encoding="utf-8").splitlines()]

    assert [r["speech_source"] for r in rows] == ["tts:sapi:A", "tts:sapi:B"]
    # The reference is what the synthesizer was given, never the ASR hypothesis.
    assert rows[0]["reference_transcript"] == "Notes on deadlock."
    assert rows[0]["asr_transcript"] == "notes on dead lock"
    assert rows[0]["asr_model"] == "fake-asr"
    assert (tmp_path / "audio/q002.wav").read_bytes() == b"A:Notes on deadlock."


def test_existing_recordings_and_transcripts_are_never_overwritten(tmp_path: Path):
    queries = tmp_path / "queries.jsonl"
    human = {
        "query_id": "q002", "intent_id": "i002", "typed_text": "Notes on deadlock.",
        "audio_path": "human.wav", "reference_transcript": "notes on uh deadlock",
        "asr_transcript": "notes on deadlock", "asr_model": "small.en",
    }
    write_queries(queries, [human])
    transcriber = FakeTranscriber()

    synthesize_and_transcribe(
        queries, tmp_path / "audio", ("A",), Path("configs/default.yaml"),
        synthesizer_factory=FakeVoice, transcriber=transcriber,
    )

    assert json.loads(queries.read_text(encoding="utf-8")) == human
    assert transcriber.calls == []
