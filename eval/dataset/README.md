# eval/dataset

This directory holds the **human-authored** evaluation dataset:

- `corpus_manifest.json` — frozen corpus file set + SHA-256 hashes
- `queries.jsonl` — query intents with `typed_text`, `reference_transcript`, `asr_transcript`
- `qrels.tsv` — document-level relevance judgments, `intent_id<TAB>doc_id<TAB>grade`
- `audio/` — spoken query recordings

It is intentionally empty. Nothing synthetic may be placed here: query intents, recordings,
verbatim transcripts and relevance judgments must all come from a person, or every reported
metric is meaningless (CLAUDE.md §2.4).

Follow `eval/collection_protocol.md` to populate it. A test asserts this directory stays free
of generated data.
