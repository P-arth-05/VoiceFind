# eval/dataset

This directory holds the **human-authored** evaluation dataset:

- `corpus_manifest.json` — frozen corpus file set + SHA-256 hashes
- `queries.jsonl` — query intents with `typed_text`, `reference_transcript`, `asr_transcript`
- `qrels.tsv` — document-level relevance judgments, `intent_id<TAB>doc_id<TAB>grade`
- `audio/` — spoken query recordings

**All four are git-ignored and stay on the local machine.** The manifest records the relative
path of every corpus document, which can expose personal filenames; `queries.jsonl` holds
transcripts of your own speech; `qrels.tsv` ties query intents to personal documents; `audio/`
holds your voice. Evaluation reads them locally and verifies the corpus against the manifest
before every run. Only this README is committed.

Query intents and relevance judgments must come from a person, or every reported metric is
meaningless (CLAUDE.md §2.4). **Recordings are the one approved exception** (ARCHITECTURE.md §15,
2026-11-22): the spoken set is text-to-speech, produced by `eval/synthesize_spoken_queries.py`,
and every row says so in its `speech_source` field.

Follow `eval/collection_protocol.md` to populate it. A test asserts this directory stays free
of generated data.
