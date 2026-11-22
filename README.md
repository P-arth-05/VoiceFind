# VoiceFind

A local-first voice-driven hybrid retrieval system for personal file search, with ASR robustness
evaluation.

Ask *"find my OS notes on deadlocks"* — by voice or text — and get the files back, with the
passage that justified each hit. Everything runs on your machine.

It is also a research instrument: it measures how Whisper transcription errors affect four
different retrieval strategies over the same personal document collection.

- `ARCHITECTURE.md` — authoritative design, data models, and research methodology
- `CLAUDE.md` — development instructions and coding principles
- `TRACKER.md` — milestone status and change history
- `eval/collection_protocol.md` — how to build the evaluation dataset

## Requirements

- **CPython 3.12.10** (pinned; see `ARCHITECTURE.md` §17)
- Windows for voice output (SAPI); retrieval and ASR are cross-platform

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

Some dependencies need specific install routes on Windows:

```bash
# Prebuilt wheel — the sdist exceeds Windows' 260-char path limit
.venv/Scripts/python -m pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary :all:
```

## Configure

Copy `configs/default.yaml` and point `ingestion.roots` at the folders you want searchable.
Scanning is strictly opt-in: with no roots configured, nothing is read, and the scanner refuses
any path that resolves outside a configured root.

```yaml
ingestion:
  roots:
    - C:/Users/me/Documents/notes
```

Everything else has working defaults. Optional components stay off until you enable them:

| Section | Default | Enable with |
|---|---|---|
| `rag.backend` | `none` | `llama_cpp` + `rag.model_path` pointing at a local `.gguf` |
| `tts.backend` | `none` | `sapi` (Windows) |
| `retrieval.filters_enabled` | `false` | `true` (kept out of the evaluation conditions) |

## Index your documents

```bash
python scripts/build_index.py --config configs/default.yaml
python scripts/build_index.py --no-dense   # BM25 only, no model downloads
```

Re-running is incremental: unchanged files cost nothing, edited files are re-chunked, deleted
files are purged. **Your original documents are never modified, moved, or copied** — only read
and hashed.

## Run

```bash
python -m voicefind.api.main --config configs/local.yaml   # API on 127.0.0.1:8000
```

### Jarvis (React interface)

Build it once (needs Node.js 20.19+), and the API serves it at **http://127.0.0.1:8000/app/**:

```bash
cd frontend
npm install
npm run build
```

Jarvis offers live captions while you speak, an animated assistant orb, result cards with
highlighted passages, and grounded answers with clickable citations that can be read aloud.
Captions while speaking come from a fast preview model (`asr.preview_model`); the transcript
that is actually searched comes from `asr.model`, the same model the evaluation uses.

For frontend development with hot reload, run `npm run dev` in `frontend/` while the API is
running. Vite serves the app at http://localhost:5173/app/ and forwards API calls to port 8000.

### Classic interface (fallback)

Streamlit is kept as a simple fallback that doesn't need Node.js or a build step:

```bash
streamlit run src/voicefind/ui/streamlit_app.py   # http://localhost:8501
```

The API works the same whether or not the React app has been built.

### Answers ("Jarvis")

To get written answers, download a small GGUF model and point the config at it:

```yaml
rag:
  backend: llama_cpp
  model_path: data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
  assistant_name: Jarvis
```

Answers are generated locally on the CPU. Expect a few seconds to around 30 seconds per answer,
depending on hardware.

The API binds to localhost and has no authentication, because it is a single-user local tool.
Binding it to another interface logs a warning and is not recommended.

Search works with nothing optional configured. Without an embedding model you get BM25 only;
without a reranker you get hybrid RRF; without a local LLM you get files and passages but no
written answer. Each missing piece disables a capability rather than breaking search.

## How retrieval works

Four independently runnable conditions, which are the same stages in different combinations:

| Condition | Pipeline |
|---|---|
| BM25-only | BM25 → document aggregation |
| Dense-only | Embeddings + FAISS → document aggregation |
| Hybrid RRF | BM25 + dense → RRF fusion → aggregation |
| Hybrid + rerank | BM25 + dense → RRF → cross-encoder → aggregation |

Chunk rankings are reduced to document rankings by a fixed first-occurrence rule, keeping the
best passage per document as its supporting evidence.

## Evaluate

The harness reports the full 4 conditions × 2 query sources (typed, Whisper) matrix with
nDCG@10, MRR and Recall@{1,5,10}, bootstrap confidence intervals, paired typed-vs-ASR deltas,
and WER analysis against human reference transcripts.

```bash
python -m eval.report results/<timestamp>     # render a finished run
python -m eval.annotate --results results/<timestamp> \
  --queries eval/dataset/queries.jsonl --qrels eval/dataset/qrels.tsv   # blind judging
```

**The evaluation dataset must be authored by a person.** Query intents, recordings, verbatim
transcripts and relevance judgments cannot be generated — see `eval/collection_protocol.md`.
`eval/dataset/` ships empty on purpose, and the harness refuses to run on a corpus whose hashes
no longer match its manifest.

## Privacy

- Documents and audio stay on this machine. There is no cloud backend for answers or speech, and
  none is reachable through configuration.
- Recorded audio is transient — transcribed, then deleted.
- Logs carry ids, hashes, scores and timings; document text and transcripts only at DEBUG.
- Indexes are persisted as plain JSON, native FAISS files and SQLite — never Python pickles, so
  a tampered index file cannot execute code.

## Tests

```bash
.venv/Scripts/python -m pytest                              # fast, offline
VOICEFIND_RUN_MODEL_TESTS=1 .venv/Scripts/python -m pytest   # also exercise real models
```

The default run is offline and model-free. The opt-in run downloads the embedding, cross-encoder
and Whisper models and verifies them against real audio.
