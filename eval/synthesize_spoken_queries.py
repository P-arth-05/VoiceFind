"""Produce the spoken query set by text-to-speech, then transcribe it with Whisper.

**Approved deviation from the collection protocol (2026-11-22).** The protocol asks for human
recordings; the author could not record every query, and chose synthetic speech for the whole
set, following the TTS-then-ASR construction of Spoken SQuAD (Lee et al., 2018). Consequences,
which the report must state:

- `reference_transcript` is the exact text given to the synthesizer. That is genuine ground truth
  for what was spoken (the synthesizer reads its input verbatim), not a copy of Whisper's output.
- Synthetic speech is cleaner and more regular than human speech, so measured WER is expected to
  **underestimate** real-user WER.

Voices alternate across queries (two speakers) and each row records its own `speech_source`.
Rows that already have `audio_path` are left untouched, so the script is resumable and never
overwrites a human recording.

Usage:
    python -m eval.synthesize_spoken_queries eval/dataset/queries.jsonl --audio-dir eval/dataset/audio
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from voicefind.common.config import load_config

DEFAULT_VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")


def voice_for(index: int, voices: Sequence[str]) -> str:
    return voices[index % len(voices)]


def synthesize_and_transcribe(
    queries_path: Path,
    audio_dir: Path,
    voices: Sequence[str],
    config_path: Path,
    synthesizer_factory=None,
    transcriber=None,
) -> dict:
    rows = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    audio_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)

    if synthesizer_factory is None:
        from voicefind.rag.tts import SapiTTS

        def synthesizer_factory(voice: str):
            return SapiTTS(voice=voice)

    if transcriber is None:
        from voicefind.asr.whisper_transcriber import WhisperTranscriber

        transcriber = WhisperTranscriber(config.asr.model)
    asr_model = getattr(transcriber, "model_name", config.asr.model)

    synthesized = transcribed = 0
    for index, row in enumerate(rows):
        if not row.get("audio_path"):
            voice = voice_for(index, voices)
            audio = synthesizer_factory(voice).synthesize(row["typed_text"])
            if not audio:
                raise RuntimeError(f"Speech synthesis produced no audio for {row['query_id']}")
            target = audio_dir / f"{row['query_id']}.wav"
            target.write_bytes(audio)
            row["audio_path"] = target.as_posix()
            row["reference_transcript"] = row["typed_text"]
            row["speech_source"] = f"tts:sapi:{voice}"
            synthesized += 1
        if not row.get("asr_transcript"):
            row["asr_transcript"] = transcriber.transcribe(row["audio_path"]).text
            row["asr_model"] = asr_model
            transcribed += 1
        print(f"{row['query_id']}  {row['asr_transcript']}", file=sys.stderr)

    queries_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return {"rows": len(rows), "synthesized": synthesized, "transcribed": transcribed}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--audio-dir", type=Path, default=Path("eval/dataset/audio"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--voice", action="append", default=None, help="repeat to alternate voices")
    args = parser.parse_args(argv)
    print(synthesize_and_transcribe(args.queries, args.audio_dir, args.voice or DEFAULT_VOICES, args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
