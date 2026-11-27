# VoiceFind — Viva Study Guide

Everything an examiner can ask about this project: each concept and technique the system uses,
how it works, why we chose it, where it lives in the code, and the questions it tends to raise.

**How to use this guide.** Everyone reads Part 1 (the project in one page) and Part 2 (the
numbers). Then each presenter studies their own part of Part 3 in depth and skims the rest:

| Presenter | Own sections in Part 3 | Questions in Part 4 |
|---|---|---|
| Parth | 3.1 IR basics, 3.14 system engineering, 3.15 security & privacy | A |
| Ayush | 3.2 extraction, 3.3 chunking, 3.4 BM25, 3.5 embeddings, 3.6 FAISS | B |
| Ashwin | 3.7 fusion, 3.8 reranking, 3.9 aggregation, 3.10 ASR, 3.11 RAG, 3.12 TTS | C |
| Krishna | 3.13 evaluation, and Part 5 (how to talk about results honestly) | D |

Where a number appears it is **measured** unless the text says otherwise. Never round a number up
or invent one in the viva; "I'd have to check, but it is in the tracker" is a fine answer.

---

## Part 1 — The project in one page

**What it is.** A local-first application that lets you search your own documents (PDF, DOCX,
PPTX, TXT) by typing or speaking a natural-language request, e.g. *"show me the notes where I
studied deadlocks."* It returns the files, ranked, with the passage that justified each one, and
can optionally write a short answer that cites those passages and read it aloud. Nothing leaves
the computer.

**What it researches.** How much do speech-recognition (Whisper) errors hurt four retrieval
strategies — BM25 (keyword), dense (embedding), hybrid RRF, and hybrid RRF + cross-encoder
reranking — when searching personal documents?

**How the experiment is built.** Each *query intent* exists in two forms: typed, and spoken (then
transcribed by Whisper). Both forms run through all four conditions (= 8 runs). Relevance
judgments are made once per intent, blind, from a pool of the top-10 results of all 8 runs, and
used to score both forms. So any typed-vs-spoken difference comes from speech, not from a
different relevance standard.

**The pipeline in one sentence each.**

1. **Scanner** walks only configured folders, SHA-256-hashes each file, and finds new, changed and deleted files.
2. **Loaders** extract text (PyMuPDF, python-docx, python-pptx, plain text) and keep page or slide numbers.
3. **Chunker** cuts text into ~220-word passages that overlap by 40 words, on sentence boundaries.
4. **BM25 index** (rank-bm25) does keyword ranking; it is saved as plain JSON.
5. **Dense index**: MiniLM embeddings (384-d) in FAISS `IndexFlatIP` give exact cosine search.
6. **RRF** fuses the two ranked lists by rank: score = Σ 1/(60 + rank).
7. **Cross-encoder** (ms-marco-MiniLM-L-6-v2) re-scores the top 20 fused passages.
8. **Aggregator** collapses passages to documents (first occurrence wins), keeping the best passage.
9. **Whisper** (faster-whisper, `small.en`, int8, beam 5, VAD) turns speech into the query text.
10. **RAG**: Qwen2.5-1.5B (4-bit GGUF, llama.cpp) answers from the top 3 passages, followed by a grounding check.
11. **TTS**: Windows SAPI reads grounded answers aloud.
12. **FastAPI** on 127.0.0.1 serves the React "Jarvis" UI, with live captions over a WebSocket.

---

## Part 2 — Numbers to know

| Fact | Value | Status |
|---|---|---|
| Corpus | 1,178 documents (101 personal course files + 1,077 public Kaggle PDFs as distractors) | frozen, SHA-256 manifest |
| Indexed | 1,069 documents → 33,698 passages | measured (pooling run) |
| Skipped | 108 scanned PDFs (no text layer), 1 password-protected | measured |
| Query intents | 59 (from a 100-query list; filename/date/file-type requests and 1 comparison excluded *before* any retrieval run) | dataset |
| Runs | 4 conditions × 2 query sources = 8 | design |
| Judging pool | 1,152 (intent, document) pairs, mean 19.5 per intent; 49 found by only one run | measured |
| Pool depth | top 10 documents per run | config |
| Spoken queries | Windows SAPI text-to-speech, alternating David and Zira voices | approved deviation |
| ASR quality | corpus WER **1.6%** (9 errors / 551 words; 5 substitutions, 4 insertions); 54/59 exact | measured |
| ASR error types | 4 split compounds (cybersecurity ×2, cyberattacks, webpages), 1 lost apostrophe | measured |
| Stability: same top-1 typed vs spoken | 95% for every condition, over all 59 intents | measured |
| Stability on the 5 error intents | top-1 kept: BM25 40% (2/5), Dense 100%, Hybrid 80%, Hybrid+rerank 80% | measured |
| Overlap@10 on the 5 error intents | BM25 72%, Dense 84%, Hybrid 68%, Hybrid+rerank 54% | measured |
| Identical top-10 over all intents | BM25 92% (all 54 exact transcripts), neural conditions 80% (7 changed from capitalisation/punctuation alone) | measured |
| Pilot nDCG@10 (synthetic queries, filename-inferred labels, 101 docs, typed) | BM25 0.377, Dense 0.446, Hybrid 0.478, Hybrid+rerank 0.580 | **pilot only** |
| Pilot MRR | 0.353 / 0.408 / 0.458 / 0.580 | **pilot only** |
| Pilot Recall@10 | 0.542 → 0.688 | **pilot only** |
| Pilot significance | rerank > hybrid, hybrid > BM25, rerank > BM25 (paired bootstrap CIs exclude 0); dense vs BM25 and hybrid vs dense not significant | **pilot only** |
| Grounding check | grounded answers reuse 68–71% of content words; a general-knowledge answer 5%; threshold 35% | measured |
| Answer latency | ~8–40 s per answer on CPU with 3 passages | measured |
| Tests | 496 Python tests passed, 6 skipped (last full run, 2026-11-22); 19 frontend tests | measured |
| **Main judged nDCG/MRR on 59 intents** | **not yet measured — judging in progress** | open |

Key parameters: chunk 220 words / overlap 40; BM25 k₁ = 1.5, b = 0.75; embedding dim 384; RRF k =
60; 100 candidates per retriever → rerank top 20 → show top 10; Whisper `small.en`, beam 5, int8,
VAD on; live captions from `tiny.en` every 0.7 s, greedy; max live audio 60 s; LLM temperature 0,
max 200 tokens, 3 passages; bootstrap 10,000 resamples, 95%, fixed seed.

---

## Part 3 — Concepts and techniques

### 3.1 Information-retrieval basics (Parth)

- **Information retrieval (IR)**: finding items (documents, passages) that satisfy an information
  need expressed as a query. Output is a *ranked list*, not a single answer.
- **Relevance**: whether a document satisfies the need. We use *graded* relevance — 0 (not
  relevant), 1 (partly), 2 (highly).
- **Inverted index**: maps each term → the list of documents containing it (a "postings list").
  This is what makes keyword search fast. rank-bm25 keeps a term-frequency table per document
  instead, which is fine at our scale.
- **Lexical vs semantic retrieval**: lexical matches exact words (BM25); semantic matches meaning
  via vectors (dense). They fail differently, which is why hybrids help.
- **Vocabulary mismatch problem**: the user says "how computers communicate", the notes say
  "TCP/UDP". Lexical retrieval cannot bridge it; dense retrieval can.
- **Two-stage retrieval**: a cheap retriever narrows millions or thousands of items to ~100, then
  an expensive, accurate model reranks the short list. Our pipeline is exactly this.
- **Precision** = relevant retrieved / retrieved. **Recall** = relevant retrieved / all relevant.
  Trade-off: showing more results raises recall and usually lowers precision.
- **Cranfield paradigm**: evaluate with a fixed collection, a fixed set of queries, and fixed
  relevance judgments (qrels), so systems can be compared fairly. Our frozen manifest + intents +
  qrels follow it.

### 3.2 Document ingestion and text extraction (Ayush)

- **PDF text layer**: a "digital" PDF stores characters; a scanned PDF stores images. PyMuPDF
  (`fitz`) reads the text layer page by page. If a PDF yields fewer than **32 characters per
  page** on average, we mark it `needs_ocr` and skip it with a warning, so it is never indexed as
  empty and silently unfindable. OCR (optical character recognition) is out of scope.
- **Encrypted PDFs**: owner-password-only PDFs are opened with an empty user password; files that
  need a real password raise `UnreadableDocumentError` and are skipped and counted. This came
  from a real crash: one locked PDF aborted the whole indexing run.
- **DOCX / PPTX**: python-docx reads paragraphs; python-pptx reads slide text, one "page" per
  slide, so a result can say "slide 12". Legacy `.doc`/`.ppt` are not supported (convert first).
- **Office lock files** (`~$file.docx`) and macOS `._` files are ignored.
- **Change detection with SHA-256**: a cryptographic hash of the file's bytes. Same bytes → same
  64-hex-digit hash; any change → a different hash. We compare against stored hashes:
  new → index, changed → delete the old passages and re-index, unchanged → skip, missing → purge.
  We use content hashes, not modification times, because mtimes change on copy without content
  changing.
- **Document identity**: `doc_id = sha256(normalised absolute path)`. Identity follows the path,
  so renaming a file makes it a new document (a stated design decision).
- **Read-only guarantee**: the pipeline opens files only for reading and never writes inside a
  document root. The scanner refuses symlinks that resolve outside configured roots.

### 3.3 Chunking (Ayush)

- **Why chunk**: a long PDF covers many topics. Embedding the whole file blurs them into one
  vector, and BM25 favours long documents. Passages give precise matches and a readable snippet.
- **Sliding window**: pack whole sentences until ~**220 words**, then start the next chunk
  **40 words** earlier (about 18% overlap), so a fact on a boundary still appears whole in one
  chunk. A sentence longer than the window is hard-split by word count.
- **Words, not tokens**: sizes are whitespace words. 220 words ≈ 300 subword tokens for English.
  We report words because calling them tokens would misstate an experimental parameter.
- **Trade-off**: small chunks are precise but lose context; big chunks keep context but dilute
  the signal, and MiniLM truncates long inputs (it was trained on short texts; its limit is about
  256 tokens).
- **Deterministic chunk ids**: `chunk_id = sha256(f"{doc_id}:{content_hash}:{chunk_index}")`.
  Re-indexing an unchanged file reproduces the same ids, and editing it changes every id, so
  stale passages can be purged unambiguously.
- Each chunk stores character offsets and a page number, used to show where a passage came from.

### 3.4 BM25 (Ayush)

BM25 (Best Matching 25, Robertson et al.) is a probabilistic ranking function and the standard
lexical baseline.

```
score(D, Q) = Σ_{q ∈ Q}  IDF(q) · f(q,D)·(k₁ + 1) / ( f(q,D) + k₁·(1 − b + b·|D|/avgdl) )
IDF(q)      = ln( (N − n(q) + 0.5) / (n(q) + 0.5) )          (rank-bm25's BM25Okapi)
```

- `f(q,D)` = how often term q occurs in chunk D; `|D|` = chunk length; `avgdl` = average chunk
  length; `N` = number of chunks; `n(q)` = chunks containing q.
- **IDF** (inverse document frequency): rare terms carry more information. Example with N = 1,000:
  "deadlock" in 10 chunks → ln(990.5/10.5) ≈ **4.55**; "notes" in 600 chunks → ln(400.5/600.5) ≈
  **−0.41**. That is negative because the term occurs in more than half the chunks; rank-bm25
  replaces negative IDFs with ε × average IDF (ε = 0.25).
- **k₁ = 1.5 (term-frequency saturation)**: the 1st and 2nd occurrences matter a lot, the 10th
  barely. Unlike raw TF-IDF, repeating a word cannot dominate the score.
- **b = 0.75 (length normalisation)**: a long chunk naturally contains more matches; b
  discounts that. b = 0 means no normalisation, b = 1 full.
- **Tokenizer**: lowercase, then `\w+` (word characters). No stemming, no stopword list —
  IDF already down-weights common words, and stemming would be an extra variable.
- **Why BM25 is fragile to ASR**: "cybersecurity" is one token and "cyber security" is two
  different tokens. A single split word removes the match. That is exactly what our stability
  analysis observed.
- **Real bug we fixed**: in tiny test corpora a term in every document can end up with a
  non-positive IDF, so filtering candidates by `score > 0` dropped real matches. We filter by
  query-term overlap instead.
- **Persistence**: we save the tokenized corpus as plain JSON (with format and tokenizer version
  checks) and rebuild the `BM25Okapi` object on load — never `pickle` (see 3.15).

### 3.5 Dense retrieval and sentence embeddings (Ayush)

- **Embedding**: a fixed-length vector representing text meaning; similar meanings → nearby
  vectors.
- **Transformer encoder**: a stack of self-attention layers. Every token attends to every other
  token, producing contextual token vectors. BERT is the classic encoder.
- **Sentence embeddings (Sentence-BERT)**: plain BERT token vectors are poor sentence vectors.
  Sentence-BERT fine-tunes a siamese network so that **mean pooling** (average of token vectors)
  gives a good sentence vector.
- **Our model: `all-MiniLM-L6-v2`** — a 6-layer, 384-dimension MiniLM (a distilled, smaller BERT),
  trained with **contrastive learning** on over 1 billion sentence pairs: pull paired texts
  together and push in-batch negatives apart. Small, fast on CPU, good general quality. Inputs
  longer than ~256 word-pieces are truncated.
- **Bi-encoder**: query and passage are encoded *separately*, so all passage vectors can be
  computed once at indexing time; a query costs one encoding plus a vector search.
- **Cosine similarity**: `cos(q,d) = q·d / (‖q‖‖d‖)`, from −1 to 1. After **L2-normalising**
  vectors to length 1, the dot product equals cosine. We normalise inside the index, so the
  invariant cannot be forgotten.
- **Strengths/weaknesses**: handles paraphrase and vocabulary mismatch; weaker on exact
  identifiers (course codes, names, numbers) and rare jargon. In our stability analysis it
  ignored split compounds but reacted to capitalisation and punctuation.

### 3.6 Vector search with FAISS (Ayush)

- **FAISS** (Facebook AI Similarity Search) is a library for nearest-neighbour search over
  vectors.
- **`IndexFlatIP`**: "flat" = brute force; it compares the query with every stored vector and
  returns the exact top k by inner product (IP). It is exact, deterministic, and has no training
  step.
- **Approximate nearest neighbour (ANN)** alternatives: IVF (cluster vectors, search only nearby
  clusters), HNSW (navigable graph), PQ (compressed vectors). They are much faster at millions of
  vectors, but approximate.
- **Why exact here**: 33,698 × 384 floats × 4 bytes ≈ 52 MB — brute force is fast enough, and an
  approximate index would add an uncontrolled source of variation to the comparison between
  conditions. Revisit at roughly 100k+ chunks.
- **Persistence**: `faiss.write_index` / `read_index` (FAISS's own binary format, not pickle) plus a
  JSON sidecar recording the model name and chunk-id order. Loading refuses a model mismatch,
  since vectors from different models are not comparable.
- **Note**: the API currently rebuilds the dense index in memory at each start (re-embeds every
  passage), which is why start-up grows with corpus size. Only the SQLite store persists between
  API restarts.

### 3.7 Hybrid retrieval and Reciprocal Rank Fusion (Ashwin)

- **Why hybrid**: lexical and dense retrieval make different mistakes. Combining them usually
  beats either alone (in our pilot: nDCG 0.478 vs 0.377 / 0.446).
- **Score fusion problem**: BM25 scores are unbounded (e.g. 3–25), cosines are in [−1, 1], and
  their distributions differ per query. Adding them (CombSUM) needs normalisation, which is
  fragile.
- **RRF** (Cormack, Clarke & Büttcher, SIGIR 2009): `RRF(d) = Σ_r 1 / (k + rank_r(d))`, k = 60.
  It uses ranks only. k damps the gap between top ranks (1/61 vs 1/62 is small), so one list
  cannot dominate, and items found by both lists collect two contributions.
- **Worked example** (k = 60): A = BM25 rank 1, dense rank 5 → 1/61 + 1/65 = 0.0318. B = BM25
  rank 3 only → 1/63 = 0.0159. C = rank 2 in both → 2/62 = 0.0323. Fused order: **C, A, B**.
- **Our implementation details**: k is configurable; ties are broken by chunk id
  (deterministic); a unit test checks that a raw score 10,000× larger cannot outrank a better
  rank; each fused result records `contributing_ranks` for debugging.

### 3.8 Cross-encoder reranking (Ashwin)

- **Cross-encoder**: concatenates `[CLS] query [SEP] passage [SEP]` into one transformer input
  and outputs one relevance score. Attention runs *across* query and passage words, so it models
  their interaction — far more accurate than comparing two independent vectors.
- **Cost**: one full forward pass per (query, passage) pair, and nothing can be precomputed. So
  it is used only on a short candidate list — our **top 20** after fusion.
- **Our model: `cross-encoder/ms-marco-MiniLM-L-6-v2`**, trained on **MS MARCO** (Microsoft's
  dataset of real Bing queries with human-marked answer passages). On personal documents it is
  **zero-shot** (never trained on this domain) — a reported limitation.
- **Bi-encoder vs cross-encoder** in one line: bi-encoders are for *recall* over many passages,
  cross-encoders are for *precision* over a few.
- **Design guard**: the `Reranker` takes an explicit candidate list, so it physically cannot be
  called on the whole corpus.
- Related ideas you may be asked about: monoBERT (Nogueira & Cho 2019, BERT reranking), ColBERT
  (late interaction — token-level vectors, a middle ground between bi- and cross-encoders).

### 3.9 The four conditions and passage-to-document aggregation (Ashwin)

| Condition | Stages |
|---|---|
| BM25-only | BM25 → aggregate |
| Dense-only | Dense → aggregate |
| Hybrid RRF | BM25 + Dense → RRF → aggregate |
| Hybrid + rerank (default in the app) | BM25 + Dense → RRF → cross-encoder → aggregate |

- All four are **one pipeline with stages switched by configuration**, behind shared
  `Retriever` / `Fuser` / `Reranker` / `Aggregator` protocols (Python structural typing). No
  condition has its own codepath, so the comparison is fair.
- **Why aggregate**: retrieval ranks passages, but users want files and our qrels are per
  document.
- **First-occurrence rule**: walk the ranked passages in order; the first passage seen from each
  document sets its rank and becomes its `supporting_passage`; later passages from that document
  are dropped. Equivalent in spirit to "MaxP" (best passage represents the document).
- **Never re-sort by score**: BM25, RRF and cross-encoder scores live on different scales; only
  each stage's own ordering is trusted.
- **Accepted trade-off**: a document gets no extra credit for having many relevant passages.
- **Filters** (file type, filename, folder, date) exist but are off by default and kept out of the
  four primary conditions. They are applied after retrieval on an over-fetched pool.

### 3.10 Speech recognition with Whisper (Ashwin)

- **Digital audio**: microphone samples → **16 kHz** (16,000 samples/s, enough for speech whose
  energy is mostly < 8 kHz, by the Nyquist theorem), **16-bit PCM** (raw integer samples), mono.
- **Spectrogram / log-Mel**: Whisper converts 30-second windows of audio into an 80-channel
  log-Mel spectrogram — energy over time in frequency bands spaced like human hearing (Mel scale),
  on a log scale.
- **Whisper** (OpenAI, Radford et al. 2022): an encoder–decoder transformer trained on 680,000
  hours of weakly supervised web audio. The encoder reads the spectrogram; the decoder generates
  text tokens one at a time, conditioned on the audio and previous tokens. `.en` models are
  English-only (more accurate for English at the same size).
- **Sizes**: tiny (39M params), base, small (244M), medium, large. We use **`small.en`** for the
  searched transcript (accuracy vs CPU speed) and **`tiny.en`** for live captions.
- **Decoding**: *greedy* picks the most likely token each step; **beam search** (width 5) keeps
  the 5 best partial transcripts and picks the best complete one — more accurate, slower. Final
  transcript uses beam 5; live captions use greedy (beam 1) for speed.
- **faster-whisper**: reimplementation on **CTranslate2**, an optimised inference engine, with
  **int8 quantisation** (weights stored as 8-bit integers instead of 32-bit floats): ~4× less
  memory and several times faster on CPU, with a small accuracy cost.
- **VAD (voice activity detection)**: the Silero VAD model detects speech segments and removes
  silence before decoding. We enabled it after Whisper "hallucinated" the word "You" from silence,
  which was then searched. (Hallucination on silence is a known Whisper behaviour.)
- **Live transcription design**: browser `AudioWorklet` downsamples mic audio to 16 kHz int16 →
  binary WebSocket frames to `/ws/transcribe` → server re-runs `tiny.en` every 0.7 s of new audio
  for partial captions → on stop, `small.en` transcribes the whole buffer → the *final*
  transcript is searched. Partial captions never reach retrieval or evaluation. Audio is kept in
  memory only, capped at 60 s, and discarded on stop, cancel, disconnect or error.
- **WER (word error rate)**: `WER = (S + D + I) / N`. S = substituted words, D = deleted, I =
  inserted, N = words in the reference; computed with word-level Levenshtein (edit) distance after
  normalisation (lowercase, punctuation stripped; normaliser `lower_strip_punct_v1`). WER can
  exceed 100% because of insertions.
  - **Worked example from our data**: reference "i need the certificate from my *cybersecurity*
    course" (8 words); Whisper: "... *cyber security* course" → 1 substitution
    (cybersecurity→cyber) + 1 insertion (security) = 2/8 = **25%** for that query.
  - **Corpus WER** sums errors over all queries and divides by total reference words: 9/551 =
    1.6%. **Mean query WER** averages per-query WERs (1.7%) and weights short queries more.
- **Three separate fields**: `typed_text` (what was typed), `reference_transcript` (exactly what
  was said — ground truth for WER), `asr_transcript` (Whisper's output). Never merged, because an
  ASR error *changes the query*; it is not just noise on a fixed query.

### 3.11 Retrieval-augmented generation and the grounding check (Ashwin)

- **RAG**: retrieve relevant passages, then give them to a language model as context, so the
  answer is based on your documents rather than the model's memory, and can cite sources.
- **LLM**: a decoder-only transformer that predicts the next token. "Instruct" models are
  fine-tuned to follow instructions.
- **Our model**: **Qwen2.5-1.5B-Instruct**, 1.5 billion parameters, chosen to run on a laptop
  CPU.
- **Quantisation, GGUF, Q4_K_M**: weights stored at ~4 bits instead of 16, shrinking the model to
  ~1.1 GB with modest quality loss. GGUF is llama.cpp's model file format; Q4_K_M is a "k-quant"
  scheme (blockwise 4-bit, medium variant).
- **llama.cpp / llama-cpp-python**: a C/C++ inference engine for quantised models on CPU, with
  Python bindings.
- **Generation settings**: temperature 0 (always pick the most likely token, so output is
  deterministic), at most 200 new tokens, top 3 passages truncated to a character budget.
- **Prompt**: the system prompt says to answer only from the numbered excerpts, cite them as [1],
  [2], and otherwise reply exactly "I could not find an answer in your documents." The rules are
  **restated at the end** of the user message, because small models follow the most recent
  instruction best (measured: about 3× faster and more consistent citing).
- **Hallucination**: fluent but unsupported output. Our small model sometimes answered from
  general knowledge, or wrote list numbering like "[1] … [2]" that looked like citations.
- **Grounding check** (`is_grounded`): an answer is grounded if it is the exact refusal, *or* it
  (a) cites at least one real passage number **and** (b) at least **35%** of its content words
  (lowercase, 4+ letters, not stopwords, crude plural folding) appear in the passages. Measured:
  grounded answers 68–71%, a general-knowledge answer 5%. Ungrounded answers are shown behind a
  warning in Jarvis, never spoken, and withheld from `/search`. **It is a heuristic, not a proof
  of correctness** — an answer can reuse passage words and still be wrong.
- **Concurrency**: llama.cpp is not thread-safe; two overlapping requests crashed the server
  (native `GGML_ASSERT`). Generation is serialised with a lock.
- **Architectural rule**: retrieval modules never import `rag/`. Search works with no LLM.

### 3.12 Text-to-speech (Ashwin)

- **Windows SAPI** (Speech API) via PowerShell's `System.Speech` — offline and built into
  Windows, so no extra dependency is needed. Output is a WAV returned by `/speak`.
- **Security detail**: the answer text is written to a temporary file that PowerShell reads,
  instead of being pasted into the command line. Text derived from documents can therefore never
  be executed as a command (command injection).
- Limitation: Windows-only.
- The same SAPI engine (David and Zira voices) generated the spoken versions of the evaluation
  queries.

### 3.13 Evaluation methodology (Krishna)

**Test collection.**

- **Frozen corpus**: `corpus_manifest.json` lists every document with its SHA-256; the harness
  refuses to run if any file is missing, changed, or unlisted.
- **Intents and query scope**: 59 content-based intents. Filename, date and file-type requests
  were excluded *before any retrieval run*, because the system searches content, not metadata.
- **Spoken queries by TTS**: an approved deviation from the original plan of human recordings.
  The reference transcript is the synthesiser input, so it is exact ground truth for WER. This
  follows the TTS-then-ASR construction of Spoken SQuAD (Lee et al. 2018). Limitation: synthetic
  speech is cleaner than human speech, so WER is underestimated.

**Pooling and judging.**

- **Pooling** (the TREC method): judging every document for every query is impossible, so you
  judge only the union of the top-k results from all systems being compared. Our pool is the
  top 10 of all **8 runs** (4 conditions × typed/spoken), so a document found only by, say, dense
  retrieval on the spoken query still gets judged.
- **Blind judging** (`eval/annotate.py`): the judge sees the intent and the document, shuffled,
  never which system, rank or query source found it. This prevents favouring the "expected
  winner". Judgments are append-only and resumable.
- **qrels** (query relevance judgments): rows of `intent_id, doc_id, grade`. Keyed by intent, so
  typed and spoken versions share the same labels.
- Unjudged documents outside the pool are treated as non-relevant (standard pooling
  assumption).

**Metrics** (computed with `ranx` over document rankings):

- **DCG@k** = Σ_{i=1..k} rel_i / log₂(i + 1). **nDCG@k** = DCG@k / IDCG@k, where IDCG is the DCG
  of the ideal ordering. Range 0–1. (ranx's `ndcg` uses this linear gain; another common variant
  uses 2^rel − 1.)
  - *Worked example*: grades at ranks 1–3 = [2, 0, 1] → DCG = 2/1 + 0/1.585 + 1/2 = 2.5. Ideal
    [2, 1, 0] → 2 + 1/1.585 = 2.631. nDCG@3 = 2.5/2.631 = **0.950**.
- **MRR** (mean reciprocal rank) = average over queries of 1/rank of the first relevant document
  (0 if none in the list). First → 1, second → 0.5, third → 0.33.
- **Recall@k** = relevant documents in the top k / all relevant documents for that intent.
- Supplementary: **Precision@k**, **F1@k** (harmonic mean of P and R), **Success@k** (hit rate:
  at least one relevant document in the top k — the ranked-list version of "accuracy").
- Why several metrics: nDCG uses graded relevance and the whole top 10; MRR reflects "did the
  first good hit come early"; Recall@k reflects "did the files show up at all".

**Statistics.**

- **Bootstrap confidence interval**: resample the per-query scores *with replacement* 10,000
  times, compute the mean each time, and take the 2.5th and 97.5th percentiles → 95% CI. It
  makes no normality assumption, which suits small query sets. Fixed seed, so intervals can be
  reproduced.
- **Paired bootstrap**: for typed vs spoken (or condition A vs B) on the *same* intents, resample
  the per-query *differences*. If the 95% CI of the mean difference excludes 0, the difference is
  unlikely to be chance. Pairing removes between-query variance (some queries are just hard).
- **Multiple comparisons**: 8 cells invite cherry-picking; we report the full matrix.
- **Ranking stability** (`eval/stability.py`, needs no judgments): for each condition, compare
  the typed query's top 10 with the spoken query's top 10 — identical? same top-1? overlap@10 =
  |shared documents| / 10. It shows how much rankings *change*, not whether they got better or
  worse.

**Reproducibility.** Every run writes the resolved config (model names, chunk sizes, RRF k,
FAISS index type, Whisper model/VAD), the corpus hash, and the git commit hash into a new
timestamped folder; nothing is overwritten. The harness fails loudly on any missing
model/index/qrel instead of producing partial numbers. Report tables are generated from saved
runs by `eval/figures.py`, never typed by hand.

**Research pitfalls we designed against** (from ARCHITECTURE §10): judge bias (blind pooling),
the ASR confound (three separate transcript fields), ANN non-determinism (exact FAISS), sparse
judgments and small samples (bootstrap CIs), reranker domain mismatch (reported), multiple
comparisons (full matrix), and aggregation sensitivity (stated trade-off).

### 3.14 System engineering (Parth)

- **Architecture**: two loops — offline, incremental *indexing* and an interactive *query* loop —
  plus a separate offline *evaluation* harness that never touches the live index.
- **Protocols / interfaces**: Python `typing.Protocol` (structural typing) for `Retriever`,
  `Fuser`, `Reranker`, `Aggregator`, `Transcriber`, `AnswerGenerator`, `TextToSpeech`. Null
  implementations (`NullAnswerGenerator`, `NullTTS`) let the pipeline run without optional
  parts.
- **Configuration**: one YAML file mapped onto typed dataclasses (`common/config.py`); missing
  keys fall back to defaults. No model names, paths or hyperparameters are hard-coded in the
  pipeline.
- **Storage**: **SQLite** (`store.sqlite3`) holds documents (path, hash, mtime, page count) and
  chunks (text, offsets, page). The BM25 and FAISS indexes hold only ids and point into it. One
  connection is shared across FastAPI's thread pool (`check_same_thread=False` + a re-entrant
  lock).
- **FastAPI + Uvicorn**: FastAPI is a Python web framework (type-hinted, Pydantic validation,
  automatic OpenAPI docs at `/docs`); Uvicorn is the ASGI server.
  Endpoints: `GET /health`, `GET /status`, `POST /index`, `POST /search`, `POST /transcribe`,
  `POST /answer`, `POST /speak`, `WS /ws/transcribe`; the React build at `/app`.
- **WebSocket**: a persistent two-way connection over one TCP socket — used for streaming
  microphone audio up and partial captions down without repeated HTTP requests.
- **Frontend ("Jarvis")**: React 19 + TypeScript, built by Vite into static files that FastAPI
  serves; Framer Motion animations; no external fonts or CDNs (privacy). Streamlit UI kept as a
  fallback with no build step.
- **Capability-driven UI**: `/status` reports which features are available, and the UI only shows
  what the server can actually do.
- **Testing**: pytest, with ~500 tests. Offline tests use deterministic fakes (a hashing embedder,
  a word-overlap cross-encoder, a stub LLM) so they need no models. Opt-in real-model tests run
  with `VOICEFIND_RUN_MODEL_TESTS=1`. There are 19 Vitest frontend tests, and real-browser
  end-to-end runs used Playwright with Edge's fake microphone.
- **Graceful degradation**: one unreadable file is skipped and counted, never aborting the
  corpus. A missing model disables that capability; it does not break search.

### 3.15 Security and privacy (Parth)

- **Local-only**: API bound to `127.0.0.1`; binding elsewhere logs a warning. There is no cloud
  backend for LLM or TTS, and none can be configured.
- **No pickle**: Python's `pickle` can execute arbitrary code while loading a crafted file. We
  store BM25 as JSON, FAISS in its native format, and metadata in SQLite, so a tampered index file
  cannot run code.
- **Documents read-only**, scanning opt-in, symlink escapes refused.
- **Audio**: uploaded audio deleted after transcription; live audio memory-only, capped at 60 s.
- **Logging**: INFO logs carry ids, hashes, scores and timings — never document text or
  transcripts (DEBUG only, opt-in).
- **Command injection**: TTS text passed via a temp file, never interpolated into a shell command.
- **Dataset privacy**: the corpus manifest, queries, recordings and qrels are git-ignored, because
  they reveal personal documents.

---

## Part 4 — Likely viva questions with model answers

### A. Overview and architecture (Parth leads; everyone should manage these)

**Q: Explain your project in one minute.** → Part 1, paragraphs 1–3.

**Q: What is novel here?** Not a new algorithm. The contribution is a controlled measurement: a
paired typed-vs-spoken design over personal documents, comparing lexical, dense, hybrid and
reranked retrieval under the same code and judgments, with WER attribution per query. Prior
robustness work (Sidiropoulos et al. 2022, Penha et al. 2022) used public QA/web benchmarks, not
personal file collections.

**Q: Why four conditions and not just the best system?** To isolate what each stage contributes
and how each reacts to ASR noise. Because they share one pipeline, differences come from the
stages, not from implementation differences.

**Q: Why local-only? Wouldn't a cloud API be better?** Possibly better quality, but these are
personal documents, and the privacy guarantee was a design requirement. Everything — embeddings,
Whisper, the LLM, TTS — runs on a laptop CPU.

**Q: What happens if the LLM is missing?** Search still works and returns files and passages.
`rag.backend: none` uses `NullAnswerGenerator`. Retrieval modules never import the RAG module.

**Q: Why not pickle the indexes?** Unpickling can execute arbitrary code from a tampered file.
JSON, FAISS's native format and SQLite carry no such risk.

**Q: How does incremental indexing work?** SHA-256 of each file's bytes is compared with the
stored hash: new and changed files are re-chunked (old chunk ids deleted), unchanged files are
skipped, and missing ones purged. The BM25/FAISS indexes are then rebuilt from the store, because
neither rank-bm25 nor a flat FAISS index supports deletion, and a rebuild keeps them provably
consistent.

**Q: Why does start-up take long on a big corpus?** The SQLite store persists, but the in-memory
BM25 and FAISS indexes are rebuilt and every passage is re-embedded at start. Persisting the
FAISS index is listed as future work.

**Q: How do you make runs reproducible?** Frozen corpus manifest, fixed seeds, exact (not
approximate) vector search, temperature-0 generation, pinned Python and package versions, and
every run logs its config, model names, corpus hash and git commit.

### B. Indexing (Ayush)

**Q: Explain BM25. What do k₁ and b do?** See 3.4. k₁ controls term-frequency saturation, b
controls length normalisation.

**Q: Difference between TF-IDF and BM25?** BM25 saturates term frequency (k₁) and normalises by
document length (b) in a principled probabilistic form; raw TF-IDF grows linearly with term count
and has no length normalisation built in.

**Q: Why no stemming or stopword removal?** IDF already down-weights very common words. Stemming
would be one more variable in the comparison, and it can hurt exact matches on technical terms.
It is a possible improvement.

**Q: Why chunk at 220 words with 40 overlap?** About 300 tokens: inside MiniLM's comfortable input
length, big enough to carry context, small enough to stay focused. The overlap keeps
boundary sentences whole. It is configurable; we did not tune it, to avoid tuning on the test
data.

**Q: What is an embedding? How is MiniLM trained?** See 3.5: contrastive learning on ~1B sentence
pairs with in-batch negatives; mean pooling; 384 dimensions.

**Q: Why cosine similarity, and why normalise?** Cosine measures the angle and ignores vector
length. On unit vectors, inner product = cosine, so FAISS `IndexFlatIP` computes exact cosine.

**Q: Why not HNSW or IVF?** At 34k vectors (~52 MB) exact search is fast, and approximation would
be an uncontrolled variable in a comparison experiment.

**Q: What if a PDF is scanned?** Fewer than 32 characters per page → flagged `needs_ocr`, skipped
with a warning. 108 PDFs in our corpus. OCR is future work.

**Q: What is a bi-encoder?** Query and passage encoded independently; passage vectors are
precomputed. Fast, but the two texts never interact (contrast with the cross-encoder).

### C. Query side, speech and answers (Ashwin)

**Q: Why RRF instead of adding the scores?** Scores are on incomparable scales and their
distributions vary per query; RRF uses ranks only, needs no normalisation, and is robust. k = 60
is the value from the original paper.

**Q: What does k in RRF do? What if k = 0?** It damps the advantage of top ranks. With k = 0,
rank 1 gets 1.0 and rank 2 gets 0.5 — one list's top item would dominate. With k = 60, 1/61 vs
1/62 is a small step, so agreement across lists matters more.

**Q: Bi-encoder vs cross-encoder?** Bi: separate encodings, precomputable, fast, used for recall.
Cross: joint encoding with full attention between query and passage, accurate, one pass per pair,
used for precision on the top 20.

**Q: Why only rerank 20?** CPU cost: 20 forward passes per query is interactive; 34k is not. The
recall of the top 100 per retriever bounds what the reranker can fix.

**Q: Is the reranker trained on your data?** No — MS MARCO (web search). It is zero-shot on
personal documents; reported as a limitation.

**Q: How does Whisper work?** See 3.10: log-Mel spectrogram → transformer encoder → autoregressive
decoder; trained on 680k hours.

**Q: Why `small.en` and not `large`?** CPU latency. `small` is a realistic accuracy/speed balance,
and the ASR model is part of what we measure, so it is fixed and recorded.

**Q: What is beam search?** Keep the 5 most probable partial transcripts at each step and choose
the best complete one, instead of committing greedily to the top token.

**Q: What is int8 quantisation?** Storing weights as 8-bit integers instead of 32-bit floats:
~4× less memory and faster CPU inference, with a small accuracy loss.

**Q: Why do you need VAD?** Whisper hallucinated "You" from silence, and that was being searched.
VAD strips non-speech first. Because it changes the ASR setup, it is recorded with results.

**Q: Why two Whisper models?** `tiny.en` gives captions fast enough to feel live; `small.en` gives
the accurate final transcript. Only the final one is searched and evaluated.

**Q: How do you stop the LLM from making things up?** The prompt restricts it to the excerpts
with mandatory citations and a fixed refusal; temperature 0. Then the grounding check (cites a
real passage + ≥35% content-word overlap) flags anything unsupported; flagged answers are never
spoken. It is a heuristic, not a guarantee.

**Q: How did you choose 35%?** Measured on real model output over our corpus: grounded answers
reused 68–71% of their content words, a general-knowledge answer 5%. 35% sits well clear of
both. It is not tuned on the evaluation set (answers are not part of the retrieval evaluation).

**Q: What is GGUF / Q4_K_M?** llama.cpp's model file format; a 4-bit block-wise quantisation
scheme ("k-quant", medium) that shrinks Qwen 1.5B to ~1.1 GB.

**Q: What is RAG and why use it here?** See 3.11. It gives the user a direct answer with
citations back to their own files instead of only a list of files.

### D. Evaluation (Krishna)

**Q: What are your results?** Answer honestly, in this order: (1) Measured: Whisper WER 1.6%, with
errors concentrated in split compound words. (2) Measured: when a word was misheard, BM25 lost
its top result on 3 of the 5 affected intents, while dense retrieval kept all 5; neural models
were, however, sensitive to capitalisation and punctuation. (3) Pilot (synthetic queries,
filename-inferred labels): each stage improved quality, nDCG@10 0.377 → 0.580. (4) The judged
nDCG/MRR on the 59 real intents depend on blind judging, which is in progress. *(Update this
answer if judging is finished.)*

**Q: Explain nDCG. Why log₂?** See 3.13. The logarithmic discount models that users pay less
attention further down the list; dividing by the ideal DCG makes queries comparable on 0–1.

**Q: MRR vs nDCG?** MRR only looks at the first relevant result (binary); nDCG uses graded
relevance over the whole top 10.

**Q: What is pooling, and why 8 runs in the pool?** Judging only the union of top-k results from
all compared systems (the TREC approach). Pooling over all 4 conditions *and both query sources*
ensures a document found only via the spoken path is still judged; otherwise the spoken runs
would be unfairly penalised.

**Q: How do you avoid bias when judging?** Blind, shuffled presentation, with no system, rank or
source labels. Judgments are made per intent and reused for typed and spoken runs. Remaining
weakness: the same person wrote the queries and judges them, and the queries were written after
using the system.

**Q: Why bootstrap instead of a t-test?** 59 queries, per-query scores bounded in [0,1] and often
skewed, so normality is doubtful. The bootstrap is distribution-free. The paired version controls
for query difficulty.

**Q: Your spoken queries are synthetic — isn't that a big weakness?** Yes, and we say so. TTS speech
is clean, so 1.6% WER is a lower bound. Its advantage: the reference transcript is exact ground
truth. The same construction is used in Spoken SQuAD. Real recordings are future work, and the
tooling never overwrites a real recording, so they can be added.

**Q: Why exclude filename/date/file-type queries?** The system retrieves by content; those
requests need metadata search, a different task. They were excluded before any retrieval run, so
the choice could not be influenced by results.

**Q: The pilot shows reranking helps — can you claim that?** Only as a pilot: LLM-written
queries, labels inferred from filenames, a smaller corpus, typed only. It validates the
pipeline; it is not the research result.

**Q: What does the stability analysis show, and what doesn't it?** It shows how much each
condition's ranking *changes* when the typed query is replaced by its transcript; it needs no
judgments. It does not say which ranking is better — that needs the qrels.

**Q: WER formula? Can it exceed 100%?** (S + D + I) / N; yes, via insertions.

**Q: Why is BM25 more affected by ASR errors than dense?** BM25 needs exact token matches; a split
compound creates different tokens. Dense embeddings map "cyber security" and "cybersecurity" to
nearby vectors.

---

## Part 5 — Talking about results honestly

- Always label numbers: **measured**, **pilot**, or **not yet measured**. Mixing them is the fastest
  way to lose an examiner's trust.
- Never state the judged nDCG/MRR on the 59 intents unless the scored run has actually been done.
  If it is done before the viva, regenerate the report tables with `eval/figures.py` and update
  Part 2 and slide 23.
- If asked something we did not measure (e.g. latency per condition, GPU speed), say it was not
  measured and how you would measure it.
- Good phrasing for limitations: "We chose X because Y; the cost is Z, which we report." Every
  limitation in slide 23 has such a reason.

---

## Part 6 — Glossary

| Term | Meaning |
|---|---|
| ANN | Approximate nearest neighbour search (IVF, HNSW, PQ) |
| ASGI | Python's async server interface; Uvicorn implements it, FastAPI runs on it |
| ASR | Automatic speech recognition |
| Beam search | Decoding that keeps the k best partial hypotheses |
| Bi-encoder | Encodes query and document separately into vectors |
| Bootstrap | Resampling with replacement to estimate uncertainty |
| BM25 | Probabilistic lexical ranking function with TF saturation and length normalisation |
| Chunk / passage | A ~220-word piece of a document; the unit of retrieval |
| Cosine similarity | Angle-based similarity of two vectors |
| Cross-encoder | Scores a (query, passage) pair jointly in one transformer pass |
| CTranslate2 | Optimised inference engine used by faster-whisper |
| DCG / nDCG | (Normalised) discounted cumulative gain |
| Dense retrieval | Retrieval by embedding similarity |
| FAISS | Library for vector similarity search |
| GGUF | llama.cpp's quantised model file format |
| Grounding | Whether an answer is supported by the given sources |
| Hallucination | Fluent model output not supported by sources |
| IDF | Inverse document frequency: rarer terms weigh more |
| Intent | The information need behind a query, independent of phrasing; the join key for scoring |
| Log-Mel spectrogram | Time–frequency representation of audio on a perceptual scale |
| MRR | Mean reciprocal rank of the first relevant result |
| MS MARCO | Microsoft's large passage-ranking dataset from Bing queries |
| PCM | Raw digital audio samples |
| Pooling | Judging only the union of top results from all compared systems |
| qrels | Query relevance judgments: (intent, document, grade) |
| Quantisation | Storing weights in fewer bits (int8, 4-bit) |
| RAG | Retrieval-augmented generation |
| Recall@k | Share of relevant documents found in the top k |
| RRF | Reciprocal rank fusion: Σ 1/(k + rank) |
| SAPI | Windows Speech API (text-to-speech) |
| SHA-256 | Cryptographic hash; used for change detection and deterministic ids |
| TTS | Text-to-speech |
| VAD | Voice activity detection: finds speech vs silence |
| WebSocket | Persistent two-way network connection |
| WER | Word error rate: (S + D + I) / N |
| Zero-shot | Applying a model to a domain it was not trained on |

## Key references

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR.
- Reimers & Gurevych (2019), *Sentence-BERT*, EMNLP.
- Nogueira & Cho (2019), *Passage Re-ranking with BERT*.
- Bajaj et al. (2016), *MS MARCO*.
- Johnson, Douze & Jégou (2019), *Billion-scale similarity search with GPUs* (FAISS).
- Radford et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- Järvelin & Kekäläinen (2002), *Cumulated gain-based evaluation of IR techniques* (nDCG).
- Thakur et al. (2021), *BEIR*; Sidiropoulos et al. (2022) and Penha et al. (2022) on query-noise robustness; Lee et al. (2018), *Spoken SQuAD*.
