# eval/synthetic — LLM-generated queries (NOT the research dataset)

This folder holds a **synthetic** query set for trying VoiceFind on the real frozen corpus,
exercising the evaluation harness end to end, and piloting query styles. Every file here except
this README is git-ignored, because the queries name personal documents and people.

**It must never be reported as the M16 dataset or mixed into `eval/dataset/`** (CLAUDE.md §2.4).

## How it was made

- An LLM wrote the queries from **document filenames and folder names only**. No document
  content was read.
- They imitate a person asking someone else for a file: polite requests, vague recollections,
  misspellings, British spellings, disambiguation between two courses, and Hinglish. Each query
  carries a `style` tag.
- Each query carries a `difficulty` tag:
  - `title_words` — the request reuses words likely to appear in the document.
  - `topical` — the request describes the subject rather than naming it.
  - `metadata_only` — the request can only be matched through a filename or lecture number,
    which VoiceFind does not index. Expect these to fail; that is the point.
- Every record has `source: synthetic_llm` and `label_basis: filename_inference`.

## Relevance labels are inferred, not judged

- The document a query was written for gets grade **2**.
- A copy of the same document in another format (e.g. the PDF and DOCX of one resume) also gets
  grade **2**.
- An obvious sibling gets grade **1**: a draft vs. the final report, or the same topic's lecture
  from the other course.
- Every other document counts as non-relevant, even if a person would accept it. Similar resume
  versions are the main case, so scores are biased **downward** for resume queries.
- Queries written by an LLM tend to share vocabulary with titles, which can favour BM25.

## Files (local only)

- `queries.jsonl` — 60 query intents, typed text only. There is no audio and no ASR text.
- `qrels.tsv` — inferred grades, keyed by `intent_id` and `doc_id`.
- `targets.tsv` — a human-readable key from qrels to relative paths.
- `build_synthetic.py` — regenerates the three files above from the frozen manifest.

## Using it

```python
from pathlib import Path
from eval.run_ablation import RunPaths, run_ablation
paths = RunPaths(
    corpus_manifest=Path("eval/dataset/corpus_manifest.json"),
    queries=Path("eval/synthetic/queries.jsonl"),
    qrels=Path("eval/synthetic/qrels.tsv"),
    results_dir=Path("results/synthetic"),
)
```

If you plan to write your own M16 queries, consider doing that **before** reading these, so
yours don't drift towards this phrasing.
