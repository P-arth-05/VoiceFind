# Dataset Collection Protocol

Operational steps for building VoiceFind's evaluation dataset. The design rationale is in
`ARCHITECTURE.md` §15; this file is the checklist you actually follow.

**This dataset must be authored by a person.** Query intents, spoken recordings, verbatim
transcripts, and relevance judgments cannot be generated or inferred — fabricating any of them
would invalidate every number the project reports (`CLAUDE.md` §2.4). Nothing in `eval/dataset/`
should ever be synthetic.

---

## 1. Freeze the corpus

The corpus must not change once judging starts; a changed corpus is a different experiment.

```bash
python -c "
from pathlib import Path
from eval.dataset_io import write_corpus_manifest
root = Path('C:/path/to/your/documents')
write_corpus_manifest('eval/dataset/corpus_manifest.json', root)
"
```

With no file list given, every indexable document under the root is frozen. Office `~$` lock
files, macOS `._` files and unsupported types are excluded automatically, so the manifest lists
exactly what the indexer will see.

The runner re-verifies the corpus before each run and refuses to proceed if any listed document
is missing or changed, **or if an unlisted document has been added**.

The manifest records every document's relative path, which can expose personal filenames, so it
is git-ignored and stays on the machine that holds the corpus. Don't commit it.

Target: enough documents that retrieval is non-trivial. A handful of files makes every condition
score 1.0 and measures nothing.

## 2. Author query intents (target: 50–100)

An *intent* is what you were looking for, independent of phrasing. One intent gets one set of
relevance judgments and is shared by its typed and spoken variants.

For each intent, write one row in `eval/dataset/queries.jsonl`:

```json
{"query_id": "q001", "intent_id": "os-deadlock-conditions", "typed_text": "my OS notes on the four deadlock conditions"}
```

Guidance:
- Write intents **before** running any retrieval. Writing them after seeing results biases the
  set toward what the system already finds.
- Cover a realistic spread: some keyword-ish, some paraphrased, some where the document never
  uses your words (those are what dense retrieval is for).
- Each intent must have at least one genuinely relevant document in the corpus.

## 3. Record the spoken variants

For each intent, record yourself speaking the query.

- **Primary set: read the typed query aloud verbatim.** This keeps WER a clean measurement of
  transcription error rather than a mix of transcription error and rephrasing.
- A natural-paraphrase set is optional and must be labelled as a separate set, never mixed into
  the verbatim set.
- Keep recordings in a consistent, quiet setting; note the microphone used.

Store each recording and reference it as `audio_path`.

## 4. Write the verbatim reference transcript — by hand

Listen to each recording and type **exactly what you hear**, including any stumbles.

```json
{"query_id": "q001", "intent_id": "os-deadlock-conditions",
 "typed_text": "my OS notes on the four deadlock conditions",
 "audio_path": "eval/dataset/audio/q001.wav",
 "reference_transcript": "my OS notes on the four deadlock conditions"}
```

`reference_transcript` is ground truth and must never be copied from Whisper's output — doing so
would make WER identically zero and destroy the experiment's only ASR measurement.

## 5. Generate the ASR transcripts

```bash
python -c "
from voicefind.asr.whisper_transcriber import WhisperTranscriber
t = WhisperTranscriber()  # small.en per §16
print(t.transcribe('eval/dataset/audio/q001.wav').text)
"
```

Add `asr_transcript` and `asr_model` to each row. Keep all three text fields — `typed_text`,
`reference_transcript`, `asr_transcript` — separate and permanent.

## 6. Build the judgment pool

Run the ablation to produce rankings for all four conditions and both query sources:

```bash
python -m eval.run_ablation  # see RunPaths; or call run_ablation() directly
```

The pool is the union of top-k document results across **all four conditions and both query
sources**, so nothing findable by only one path is excluded from judging.

## 7. Judge blind

```bash
python -m eval.annotate \
  --results results/<timestamp> \
  --queries eval/dataset/queries.jsonl \
  --qrels eval/dataset/qrels.tsv \
  --store data/index/store.sqlite3
```

The tool shows one document at a time, shuffled, with no system / rank / query-source label. You
see the intent and the document; you do not see who retrieved it.

Grades: `0` not relevant, `1` partially relevant, `2` relevant.

Rules:
- Judge **all** pooled documents for an intent, including ones that look obviously wrong.
- Never revise a judgment because it hurts a score. Revise only if you misread the document, and
  edit `qrels.tsv` by hand so the change is deliberate and visible in version control.
- The tool is append-only and resumable; stop and continue freely.

## 8. Run the evaluation

With the dataset complete, the harness reports the full 4 × 2 matrix with bootstrap confidence
intervals, paired typed-vs-ASR deltas, and WER analysis. Report the whole matrix, not the best
cell (§10 on multiple comparisons).

---

## Checklist

- [ ] Corpus frozen and manifest written
- [ ] 50–100 intents authored before any retrieval was run
- [ ] Spoken recording per intent
- [ ] Human verbatim `reference_transcript` per recording
- [ ] Whisper `asr_transcript` + `asr_model` recorded
- [ ] Pool built from all 4 conditions × both sources
- [ ] All pooled documents judged blind
- [ ] Full matrix reported with CIs
