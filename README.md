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
- `docs/VIVA_STUDY_GUIDE.md` — every concept and technique used here, explained for the viva
- `docs/DEMO_SCRIPT.md` — step-by-step script for the live demo

---

## Set up on a new computer (Windows, step by step)

This is the exact procedure for a fresh Windows 10/11 machine. Every command is for
**PowerShell**, run from the project folder unless a step says otherwise. Allow about an hour the
first time; most of it is downloads.

### 0. What the machine needs

| | Minimum | Notes |
|---|---|---|
| OS | Windows 10 or 11, 64-bit | Speech output uses Windows SAPI. Search and voice input also work on macOS/Linux (see the end of this section). |
| RAM | 8 GB | 16 GB is more comfortable when answer generation is on. |
| Disk | ~6 GB free | Python packages ~3 GB, models ~2 GB, plus the index. |
| CPU | any modern x86-64 | No GPU is needed or used. |
| Microphone | any | Only for voice queries. |
| Internet | for the first setup | Or bring the models on a USB drive (step 4b) and set up offline. |

### 1. Install the tools

1. **Python 3.12** (64-bit) from python.org. The project is pinned to the 3.12 series
   (`requires-python = ">=3.12.10,<3.13"`) and was tested on **3.12.10**. Python 3.13 or 3.11 will
   be rejected by the installer. Keep the *py launcher* option ticked.
2. **Git** from git-scm.com (or skip it and copy the project folder instead — step 2).
3. **Node.js 22 LTS** (anything ≥ 20.19) from nodejs.org. Only needed to build the web interface.

Open a **new** PowerShell window afterwards and check:

```powershell
py -3.12 --version      # Python 3.12.x
git --version
node --version          # v20.19 or newer
```

### 2. Get the code

```powershell
cd $HOME\Desktop
git clone https://github.com/P-arth-05/VoiceFind.git
cd VoiceFind
```

If you copy the folder from another computer instead (USB, zip), **leave out** `.venv\`,
`frontend\node_modules\` and `data\index\`. A virtual environment cannot be moved between
computers, and the index is rebuilt automatically. Keep the path short (e.g. `C:\VoiceFind`) to
stay clear of Windows' 260-character path limit.

### 3. Create the Python environment and install packages

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints-windows.txt
```

`constraints-windows.txt` pins every package to the exact version of the working environment, so
the new machine gets the same versions that were tested. (Without `-c ...` pip picks the newest
versions, which may behave differently.)

Answer generation needs `llama-cpp-python`, installed separately from its **prebuilt** CPU wheel.
Building it from source fails on Windows because of the 260-character path limit:

```powershell
.venv\Scripts\python -m pip install llama-cpp-python==0.3.36 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary :all:
.venv\Scripts\python -c "import llama_cpp; print('llama.cpp', llama_cpp.__version__)"
```

The second line must print a version. pip can report success even when this install went wrong,
so do not skip the check.

> We call `.venv\Scripts\python` directly instead of activating the environment, so PowerShell's
> script execution policy never gets in the way.

### 4. Get the models (~2 GB)

Five models are used, all run locally:

| Model | Used for | Size |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | dense retrieval (embeddings) | ~90 MB |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | reranking | ~90 MB |
| Whisper `small.en` (faster-whisper) | final transcript of voice queries | ~480 MB |
| Whisper `tiny.en` (faster-whisper) | live captions while speaking | ~75 MB |
| Qwen2.5-1.5B-Instruct Q4_K_M (GGUF) | optional written answers | ~1.1 GB |

**4a. With internet** — download everything once:

```powershell
.venv\Scripts\python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); print('retrieval models ok')"
.venv\Scripts\python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8'); WhisperModel('tiny.en', device='cpu', compute_type='int8'); print('whisper models ok')"
.venv\Scripts\python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir='data/models'))"
```

If a download stalls at 0% or hangs, run `$env:HF_HUB_DISABLE_XET = "1"` in the same window and
repeat the command. Some networks block Hugging Face's newer transfer protocol, and this setting
falls back to plain HTTP.

**4b. Without internet (copy from a machine that already has them):**

| Copy from the working machine | To the same place on the new machine |
|---|---|
| `%USERPROFILE%\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2` | `%USERPROFILE%\.cache\huggingface\hub\` |
| `%USERPROFILE%\.cache\huggingface\hub\models--cross-encoder--ms-marco-MiniLM-L-6-v2` | same |
| `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-small.en` | same |
| `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-tiny.en` | same |
| `<project>\data\models\qwen2.5-1.5b-instruct-q4_k_m.gguf` | `<project>\data\models\` |

Then, in every PowerShell window you start VoiceFind from, run `$env:HF_HUB_OFFLINE = "1"` first.
The libraries then use the copied files and never try the network.

### 5. Build the web interface (Jarvis)

```powershell
cd frontend
npm ci
npm run build
cd ..
```

This creates `frontend\dist\`, which the API serves at `/app`. You only need to repeat it after
changing frontend code. (Alternatively copy a built `frontend\dist\` folder from another machine
and skip Node.js entirely.)

### 6. Choose the documents and write your config

1. Put the documents you want searchable in one folder, for example `C:\VoiceFindDemo`.
   Supported: **PDF, DOCX, PPTX, TXT** (not `.doc`/`.ppt` — convert those first). Scanned PDFs
   with no text layer are skipped.
2. Create `configs\local.yaml` (it is git-ignored, because it contains your own paths):

   ```powershell
   notepad configs\local.yaml
   ```

   and paste:

   ```yaml
   logging:
     level: INFO

   ingestion:
     roots:
       - C:/VoiceFindDemo          # forward slashes; add more folders as more "- " lines

   rag:                          # written answers; set backend: none to turn off
     backend: llama_cpp
     model_path: data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
     assistant_name: Jarvis
     max_passages: 3             # fewer passages = faster answers on a CPU

   tts:                          # answers read aloud via Windows SAPI; backend: none to turn off
     backend: sapi
   ```

   Anything you leave out takes its default from the code (see `configs\default.yaml` for every
   option). Paths such as `data/index` are relative, so **always start VoiceFind from the project
   folder**.

> **Keep a demo folder small.** At every start-up the API re-reads changed files incrementally,
> but it **re-embeds all passages** to rebuild the in-memory search indexes. A few hundred
> documents start quickly; our full 1,178-document evaluation corpus (33,698 passages) takes
> much longer on a laptop CPU. Time the start-up on the demo machine before the presentation.

Your documents are never modified, moved or copied — only read and hashed. Scanning is opt-in:
with no roots configured nothing is read, and the scanner refuses paths outside the roots.

### 7. Start VoiceFind

```powershell
.venv\Scripts\python -m voicefind.api.main --config configs/local.yaml
```

The first start loads the models and indexes the folder. When you see
`Uvicorn running on http://127.0.0.1:8000`, open **http://127.0.0.1:8000/app/** in Edge or
Chrome. Click the microphone once and **allow microphone access**. Browsers allow the microphone
on `127.0.0.1` without HTTPS.

Leave this window open; closing it stops VoiceFind. To check what loaded, open
http://127.0.0.1:8000/status. It lists the number of documents and passages, plus which features
are available (dense retrieval, reranking, voice, answers, speech).

**Fallback interface** (no Node.js build needed). With the API still running, open a second
PowerShell window in the project folder:

```powershell
.venv\Scripts\streamlit run src/voicefind/ui/streamlit_app.py     # http://localhost:8501
```

### 8. Verify the installation

```powershell
.venv\Scripts\python -m pytest -q        # offline, uses no models; expect only passes and skips
cd frontend; npm test; cd ..             # 19 frontend tests
```

### 9. Before a demo — checklist

- [ ] Laptop on mains power; Windows *Focus*/do-not-disturb on; volume up.
- [ ] `$env:HF_HUB_OFFLINE = "1"` if the venue has no reliable internet (models must already be on disk).
- [ ] API started **at least 5 minutes early**; wait for `Uvicorn running`.
- [ ] Warm up: one typed search, one voice search and one answer. The first call of each loads a model and is slow.
- [ ] `http://127.0.0.1:8000/status` shows the expected document count and all capabilities `true`.
- [ ] Microphone permission granted in the browser and in Windows *Settings → Privacy & security → Microphone*.
- [ ] Every demo query rehearsed on **this** document folder (`docs/DEMO_SCRIPT.md`).
- [ ] Streamlit fallback tested once; the Jarvis screenshot slide ready as the last resort.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `py -3.12` not found | Python 3.12 is not installed, or was installed without the py launcher. Reinstall from python.org. |
| pip: *requires a different Python* | The venv was made with another Python version. Delete `.venv` and redo step 3 with `py -3.12`. |
| llama-cpp-python tries to compile / fails with a long-path error | The `--extra-index-url ... --only-binary :all:` part was missing. Re-run the exact command from step 3. |
| `import llama_cpp` fails although pip said OK | Same cause: reinstall from the prebuilt wheel, then repeat the check. |
| Model download stuck at 0% | `$env:HF_HUB_DISABLE_XET = "1"`, then retry. Or copy the models (step 4b). |
| Start-up takes very long | Too many documents: every passage is re-embedded at start. Use a smaller folder. |
| `/app/` says frontend not built | Run step 5. The API itself still works, and so does the Streamlit fallback. |
| No live captions / mic does nothing | Mic permission (browser and Windows privacy settings). Use `http://127.0.0.1:8000/app/`, not the PC's network address. |
| Answer takes 30–40 s | Normal for a 1.5B model on a CPU. Results appear first; lower `rag.max_passages` to speed it up. |
| Answer shown with a warning and not read aloud | Working as designed: the model's answer was not supported by the passages (grounding check). |
| A file is missing from results | It may be a scanned PDF (no text), password-protected, or not PDF/DOCX/PPTX/TXT. The API log says which files were skipped and why. |
| Port 8000 already in use | `... -m voicefind.api.main --config configs/local.yaml --port 8010`, then open port 8010. |

**macOS / Linux.** Use `python3.12 -m venv .venv`, `.venv/bin/python` instead of
`.venv\Scripts\python`, and `pip install llama-cpp-python` (needs a C/C++ compiler). Set
`tts.backend: none`, since spoken answers use Windows SAPI. Everything else works the same.

---

## Indexing from the command line (optional)

The API indexes on start-up, so this is not required. It is useful to check a folder before a
demo, or to see how many files would be skipped:

```bash
.venv\Scripts\python scripts/build_index.py --config configs/local.yaml
.venv\Scripts\python scripts/build_index.py --config configs/local.yaml --no-dense   # BM25 only, no models
```

Re-running is incremental: unchanged files cost nothing, edited files are re-chunked, deleted
files are purged.

## Optional components

| Section | Default | Enable with |
|---|---|---|
| `rag.backend` | `none` | `llama_cpp` + `rag.model_path` pointing at a local `.gguf` |
| `tts.backend` | `none` | `sapi` (Windows) |
| `retrieval.filters_enabled` | `false` | `true` (kept out of the evaluation conditions) |

Search works with nothing optional configured. Without an embedding model you get BM25 only;
without a reranker you get hybrid RRF; without a local LLM you get files and passages but no
written answer. Each missing piece disables a capability rather than breaking search.

The API binds to localhost and has no authentication, because it is a single-user local tool.
Binding it to another interface logs a warning and is not recommended.

### Jarvis interface details

Jarvis offers live captions while you speak, an animated assistant orb, result cards with
highlighted passages, and grounded answers with clickable citations that can be read aloud.
Captions while speaking come from a fast preview model (`asr.preview_model`); the transcript
that is actually searched comes from `asr.model`, the same model the evaluation uses.

For frontend development with hot reload, run `npm run dev` in `frontend/` while the API is
running. Vite serves the app at http://localhost:5173/app/ and forwards API calls to port 8000.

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
and WER analysis against reference transcripts.

```bash
python -m eval.run_experiment --pooling       # phase 1: rankings only, to build the judging pool
python -m eval.annotate --results results/<timestamp> \
  --queries eval/dataset/queries.jsonl --qrels eval/dataset/qrels.tsv   # blind judging
python -m eval.run_experiment                 # phase 2: the scored run
python -m eval.report results/<timestamp>     # render a finished run
```

**The evaluation dataset must be authored by a person.** Query intents and relevance judgments
cannot be generated — see `eval/collection_protocol.md`. `eval/dataset/` is git-ignored apart
from its README, and the harness refuses to run on a corpus whose hashes no longer match its
manifest.

## Privacy

- Documents and audio stay on this machine. There is no cloud backend for answers or speech, and
  none is reachable through configuration.
- Recorded audio is transient — transcribed, then deleted; live audio is held in memory only.
- Logs carry ids, hashes, scores and timings; document text and transcripts only at DEBUG.
- Indexes are persisted as plain JSON, native FAISS files and SQLite — never Python pickles, so
  a tampered index file cannot execute code.

## Tests

```bash
.venv\Scripts\python -m pytest                                    # fast, offline
$env:VOICEFIND_RUN_MODEL_TESTS = "1"; .venv\Scripts\python -m pytest   # also exercise real models
```

The default run is offline and model-free. The opt-in run downloads the embedding, cross-encoder
and Whisper models and verifies them against real audio.
