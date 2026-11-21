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

Nothing synthetic may be placed here: query intents, recordings,
verbatim transcripts and relevance judgments must all come from a person, or every reported
metric is meaningless (CLAUDE.md §2.4).

Follow `eval/collection_protocol.md` to populate it. A test asserts this directory stays free
of generated data.
