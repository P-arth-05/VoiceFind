# VoiceFind — Architecture Plan

## 1. Architecture Overview

VoiceFind has two runtime loops that must stay decoupled:

- **Interactive loop**: user speaks/types a query → retrieval → rerank → RAG answer → spoken + visual output. Optimized for latency.
- **Research loop**: offline harness that replays a frozen query set through each retrieval condition and scores it. Optimized for reproducibility, not latency.

The design principle that makes the research requirements possible is a **single `Retriever` interface** shared by BM25 and dense retrieval. Hybrid isn't a third implementation — it's a `Fuser` composing two `Retriever` outputs, and reranking is a decorator stage on top of that. This is what lets "BM25 only / dense only / hybrid RRF / hybrid RRF + reranking" exist as four thin configuration variants over one pipeline rather than four parallel codepaths that drift apart: BM25-only and dense-only each run a single `Retriever` straight into aggregation, bypassing `Fuser` and `Reranker` entirely; hybrid RRF adds the `Fuser` stage; hybrid RRF + reranking adds `Reranker` on top of that. Each stage is independently enabled or bypassed through configuration against the same `Retriever`/`Fuser`/`Reranker`/`Aggregator` interfaces (exact per-condition stage sequence in §9).

A second principle: **indexes are disposable, derived artifacts**. The BM25 index, FAISS index, and chunk store can always be rebuilt from the original files plus a config. Original user documents are never copied, moved, or written to — only read and hashed.

A third principle, now made an explicit architectural rule rather than an implicit assumption: **file retrieval is a complete product on its own**. `AnswerGenerator` (RAG) and TTS are optional downstream consumers of retrieval output, not load-bearing parts of the search path. The pipeline must return ranked files and passages successfully even when no answer-generation or speech backend is configured. See §4's module boundary rule and §12 ("LLM and TTS") for how this is enforced.

The RAG answer-generation model and TTS engine were deliberately left until the retrieval pipeline and evaluation harness worked end-to-end (§13 milestones). Their backends are now decided and implemented: **local GGUF inference via llama-cpp-python** for answers, **Windows SAPI** for speech. Both remain optional and default to off; neither has a cloud option reachable through configuration (§14).

## 2. System Architecture Diagram

```mermaid
flowchart TB
    subgraph Input["Query Input"]
        TQ[Typed Query]
        MIC[Microphone Audio]
    end

    subgraph ASR["ASR (faster-whisper)"]
        WHISPER[Transcriber]
    end

    subgraph Ingest["Ingestion (offline, triggered by scan)"]
        SCAN[Filesystem Scanner\nSHA-256 + change detection]
        PDF[PyMuPDF Loader]
        DOCX[python-docx Loader]
        PPTX[python-pptx Loader]
        TXT[Text Loader]
    end

    subgraph Chunk["Chunking"]
        CHUNKER[Sliding-Window Chunker]
    end

    subgraph Store["Persistence (local disk only, no pickle)"]
        BM25IDX[(BM25 Index\nplain tokenized JSON)]
        FAISSIDX[(FAISS Index\nnative faiss I/O)]
        META[(Chunk/Doc Metadata\nsqlite)]
    end

    subgraph Retrieve["Retrieval (independent of RAG/TTS)"]
        BM25R[BM25Retriever]
        DENSER[DenseRetriever\nsentence-transformers]
        FUSE[RRF Fuser]
        RERANK[Cross-Encoder Reranker]
        FILTER[Metadata Filter\noptional, off by default]
        AGG[Chunk-to-Document Aggregator]
    end

    subgraph Answer["RAG + Output (optional, downstream only)"]
        RAG[Answer Generator\ndefault: none]
        TTS[TTS Engine\ndefault: none]
    end

    subgraph UI["FastAPI + Streamlit"]
        API[FastAPI Backend]
        WEB[Streamlit UI]
    end

    subgraph EvalHarness["Evaluation (offline, separate entrypoint)"]
        QSET[Frozen Query Set\ntyped + reference_transcript + whisper transcript]
        QRELS[Document-Level Relevance Judgments]
        RUNNER[Ablation Runner]
        METRICS[ranx: nDCG/MRR/Recall + bootstrap CI]
    end

    SCAN --> PDF & DOCX & PPTX & TXT
    PDF & DOCX & PPTX & TXT --> CHUNKER
    CHUNKER --> BM25IDX
    CHUNKER --> FAISSIDX
    CHUNKER --> META

    MIC --> WHISPER --> TQ2[ASR Transcript]
    TQ --> QP[Query Pipeline]
    TQ2 --> QP

    QP --> BM25R --> FUSE
    QP --> DENSER --> FUSE
    BM25IDX -.-> BM25R
    FAISSIDX -.-> DENSER
    META -.-> BM25R & DENSER

    FUSE --> RERANK --> FILTER --> AGG
    AGG -->|"retrieval-only output: always available"| API
    AGG -.->|"optional"| RAG
    META -.-> RAG
    RAG --> TTS
    RAG -.->|"optional"| API
    TTS -.->|"optional"| API
    API --> WEB

    QSET --> RUNNER
    RUNNER --> BM25R & DENSER & FUSE & RERANK
    RUNNER --> AGG
    RUNNER --> METRICS
    QRELS --> METRICS
```

This diagram depicts the live interactive pipeline, which defaults to the hybrid RRF + reranking configuration (FUSE → RERANK → FILTER → AGG). The four **evaluation** conditions are each a different subset of these same stages, not four separate pipelines — see §9 for the exact per-condition stage sequence (BM25-only and dense-only skip FUSE and RERANK entirely).

## 3. Proposed Folder Structure

```
voicefind/
├── pyproject.toml
├── configs/
│   ├── default.yaml
│   ├── chunking.yaml
│   ├── retrieval.yaml         # includes default filters: disabled
│   └── eval/
│       ├── bm25_only.yaml
│       ├── dense_only.yaml
│       ├── hybrid_rrf.yaml
│       ├── hybrid_rerank.yaml
│       └── filtered_retrieval.yaml   # separate condition, never merged into the primary 4
├── src/voicefind/
│   ├── ingestion/              # no dependency on rag/ or asr/ — see §4 module boundary rule
│   │   ├── base.py            # DocumentLoader protocol
│   │   ├── pdf_loader.py
│   │   ├── docx_loader.py
│   │   ├── pptx_loader.py
│   │   ├── text_loader.py
│   │   └── scanner.py         # walk + SHA-256 content hash + change detection
│   ├── chunking/                # no dependency on rag/
│   │   ├── base.py            # Chunker protocol
│   │   └── sliding_window.py
│   ├── indexing/                # no dependency on rag/
│   │   ├── bm25_index.py      # persists as plain tokenized JSON, never pickle (§10)
│   │   ├── dense_index.py     # FAISS wrapper, native faiss.write_index/read_index
│   │   └── store.py           # sqlite metadata store (doc/chunk text, path, mtime)
│   ├── retrieval/                # no dependency on rag/ — must work standalone (§4, §11)
│   │   ├── base.py            # Retriever protocol
│   │   ├── bm25_retriever.py
│   │   ├── dense_retriever.py
│   │   ├── fusion.py          # RRF
│   │   ├── reranker.py        # cross-encoder
│   │   ├── filters.py         # optional post-retrieval metadata filter (§6)
│   │   └── aggregation.py     # chunk -> document ranking (§5, §8)
│   ├── asr/
│   │   └── whisper_transcriber.py
│   ├── rag/                     # only module allowed to depend on retrieval/ outputs; nothing depends on rag/
│   │   ├── answer_generator.py # NullAnswerGenerator default; LlamaCppBackend for local GGUF (§12)
│   │   └── tts.py              # NullTTS default; SapiTTS for offline Windows speech (§12)
│   ├── pipeline/
│   │   ├── index_pipeline.py  # ingestion -> chunking -> indexing
│   │   └── query_pipeline.py  # retrieval -> fusion -> rerank -> filter -> aggregate -> (optional) rag
│   ├── api/
│   │   ├── main.py
│   │   ├── routes_index.py
│   │   ├── routes_query.py    # search endpoint works with rag/tts backend = none; /answer, /speak
│   │   └── routes_live.py     # M18: /ws/transcribe live transcription (audio memory-only)
│   ├── ui/
│   │   └── streamlit_app.py   # M15: kept as the fallback interface
│   └── common/
│       ├── types.py           # Document, Chunk, RetrievalResult, etc.
│       ├── config.py
│       └── logging.py
├── eval/
│   ├── dataset/
│   │   ├── queries.jsonl       # typed queries + intent_id
│   │   ├── transcripts.jsonl   # reference_transcript (verbatim ground truth) + asr_transcript, kept separate from typed_text
│   │   ├── qrels.tsv           # document-level relevance judgments, keyed by (intent_id, doc_id)
│   │   └── corpus_manifest.json
│   ├── collection_protocol.md  # paired typed/spoken query collection + blind pooled judging steps (§15)
│   ├── run_ablation.py
│   ├── metrics.py              # wraps ranx + bootstrap CI
│   └── report.py
├── frontend/                   # M18: "Jarvis" React + TypeScript + Vite app; built to dist/, served by the API at /app
│   ├── public/pcm-worklet.js   # mic capture: downsample to 16 kHz int16 PCM in an AudioWorklet
│   └── src/                    # App, components (orb, waveform, cards, answer, settings), api client, tests
├── tests/
│   └── (mirrors src/voicefind/ layout, one test module per component)
├── data/                       # gitignored; derived only, never originals
│   ├── index/
│   └── audio_cache/            # transient by default
└── scripts/
    ├── build_index.py
    └── run_eval.sh
```

No new top-level modules were needed for this revision — every decision in this round is a rule applied to the structure already approved, with two additions: `retrieval/filters.py`, `retrieval/aggregation.py`, and `eval/collection_protocol.md`.

## 4. Component Responsibilities

| Component | Responsibility | Must NOT do |
|---|---|---|
| `scanner` | Walk configured roots, compute SHA-256 content hash + store mtime, detect new/changed/deleted files | Follow symlinks outside configured roots; write to scanned files |
| `*_loader` | Extract raw text + page/slide metadata from one file type | Chunk, embed, or interpret content |
| `chunker` | Split `Document` text into `Chunk`s with offsets | Know about BM25/FAISS/embeddings |
| `bm25_index` / `dense_index` | Build & persist a retrievable index from chunks, using safe (non-pickle) serialization | Store full chunk text (that's the metadata store's job) |
| `store` (sqlite) | Map chunk_id/doc_id ↔ text, path, mtime, offsets | Be a general-purpose app database |
| `bm25_retriever` / `dense_retriever` | Implement `Retriever.retrieve(query, k) -> list[RetrievalResult]` | Know about fusion, reranking, filtering, or RAG |
| `fusion` | Combine N ranked lists via RRF | Re-score using raw similarity (RRF is rank-only by design) |
| `reranker` | Cross-encode (query, chunk) pairs for a candidate set | Run over the full corpus (only top-K from fusion) |
| `filters` | Apply optional file_type/filename/folder/date filters to a candidate pool | Run inside the primary 4-condition ablation matrix unless explicitly configured as its own condition (§6) |
| `aggregation` | Deduplicate a ranked chunk list into a ranked document list (first-occurrence rule, §8) | Discard the winning chunk — it is retained as `supporting_passage` |
| `whisper_transcriber` | Audio → text + segment-level confidence | Discard the typed-query path or overwrite it |
| `answer_generator` | Passages + query → grounded answer with citations | Answer outside the provided passages; be required for search to succeed |
| `tts` | Answer text → audio | Block retrieval/UI threads (should be async); be required for search to succeed |
| `query_pipeline` / `index_pipeline` | Orchestrate the above in the right order, pass config through | Contain retrieval/ranking logic itself |
| `api` | Thin HTTP layer over the pipelines; return search results even with rag/tts backend = none | Contain business logic |
| `run_ablation` | Execute all condition × query-source combinations against frozen corpus+qrels, log config | Mutate the live index used by the interactive app |

**Module boundary rule (enforces §1's third principle):** `ingestion/`, `chunking/`, `indexing/`, `retrieval/` must never import from `rag/`. `rag/` may depend on `retrieval/` outputs, never the reverse. This is checked by convention now; a future lint rule (e.g. import-linter) can enforce it mechanically once the modules exist.

## 5. Data Models and Interfaces

```python
# common/types.py (conceptual, not final code)

def normalize_path(path: str) -> str:
    """Absolute, case-folded on case-insensitive filesystems, forward slashes."""
    ...

@dataclass
class Document:
    doc_id: str          # sha256(normalize_path(absolute_path)).hexdigest() — identity follows PATH, not content
    path: str            # absolute path, never duplicated into data/
    filetype: str        # pdf|docx|pptx|txt
    content_hash: str    # sha256(file_bytes) — used only for change detection, decoupled from identity
    mtime: float         # filesystem mtime, used only for date filtering (§6), never for change detection
    page_count: int | None
    needs_ocr: bool = False   # set when extracted text is implausibly sparse for a PDF (§11)

@dataclass
class Chunk:
    chunk_id: str        # sha256(f"{doc_id}:{content_hash}:{chunk_index}").hexdigest()
                          # deterministic + content-aware: a content edit changes content_hash,
                          # which changes every chunk_id for that doc, making stale chunks from the
                          # previous content_hash unambiguous to purge during incremental indexing.
    doc_id: str
    text: str
    chunk_index: int
    start_offset: int
    end_offset: int
    page_number: int | None

@dataclass
class RetrievalResult:
    chunk_id: str
    score: float
    rank: int
    source: Literal["bm25", "dense"]

    @property
    def native_score(self) -> float:         # adapter for the RankedChunk protocol (§5)
        return self.score

@dataclass
class FusedResult:
    chunk_id: str
    rrf_score: float
    contributing_ranks: dict[str, int]   # {"bm25": 3, "dense": 7}

    @property
    def native_score(self) -> float:         # adapter for the RankedChunk protocol (§5)
        return self.rrf_score

@dataclass
class RerankedResult:
    chunk_id: str
    cross_encoder_score: float

    @property
    def native_score(self) -> float:         # adapter for the RankedChunk protocol (§5)
        return self.cross_encoder_score

@dataclass
class QueryFilters:                      # §6 — optional, disabled by default
    file_type: str | None = None
    filename_pattern: str | None = None  # substring or glob
    folder_prefix: str | None = None
    modified_after: float | None = None
    modified_before: float | None = None

@dataclass
class AggregatedDocResult:               # §8 — the unit that nDCG/MRR/Recall are computed over
    doc_id: str
    rank: int
    score: float                          # == the winning input item's .native_score (§5's
                                           # RankedChunk adapter) — preserved verbatim, NOT
                                           # comparable across conditions (BM25/RRF/cross-encoder
                                           # scores are on different scales). Only the input's rank
                                           # order drives aggregation and downstream nDCG/MRR/Recall;
                                           # this field is carried through for display/debugging only.
    supporting_passage: Chunk            # best chunk for this doc; display/RAG use only, not scored

@dataclass
class ASRResult:
    text: str
    segments: list[dict]       # per-segment timing + confidence
    model_name: str

@dataclass
class QueryRecord:                       # eval dataset unit
    query_id: str
    intent_id: str              # the ONLY valid join key for scoring — links typed + spoken
                                 # variants of the same query to the same qrel rows
    typed_text: str
    audio_path: str | None
    reference_transcript: str | None  # human-verified verbatim transcript of what was actually
                                       # spoken — ground truth for WER, distinct from typed_text
                                       # (typed phrasing) and asr_transcript (Whisper's hypothesis)
    asr_transcript: str | None
    asr_model: str | None

@dataclass
class RelevanceJudgment:         # document-level, primary ground truth (§8)
    intent_id: str                # keyed by intent, not query_id — shared across typed/spoken
    doc_id: str
    grade: int                   # 0/1/2 graded relevance
```

**Interfaces (Protocols)** — the contract that makes conditions swappable:

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[RetrievalResult]: ...

class Fuser(Protocol):
    def fuse(self, result_lists: list[list[RetrievalResult]], k: int) -> list[FusedResult]: ...

class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[RerankedResult]: ...

class RankedChunk(Protocol):
    """Structural type, not a new dataclass: RetrievalResult, FusedResult, and RerankedResult
    all satisfy this already, since each exposes chunk_id + a native_score adapter property and
    is produced in rank order by its own stage. This is what lets the Aggregator accept the direct
    output of ANY retrieval condition — single-retriever, fused, or reranked — without a
    condition-specific code path, AND carry a score forward without ever comparing scores across
    conditions (native_score is read-only-per-item; the aggregator only ever reads one item's
    native_score at a time, never diffs or ranks by it)."""
    chunk_id: str

    @property
    def native_score(self) -> float:
        """Each input type's own score, under its own original meaning:
        RetrievalResult.score, FusedResult.rrf_score, or RerankedResult.cross_encoder_score.
        This is a read-access adapter only — it does NOT make the three scores commensurable."""
        ...

class Aggregator(Protocol):
    def aggregate(self, ranked_chunks: Sequence[RankedChunk]) -> list[AggregatedDocResult]: ...
    # Input MUST already be rank-ordered by its producing stage (retrieval/fusion/reranking).
    # The aggregator deduplicates by doc_id preserving that input order (first occurrence wins,
    # §8), resolves each surviving chunk_id to its Chunk via the metadata store for
    # supporting_passage, and copies that winning item's native_score into
    # AggregatedDocResult.score verbatim. It never re-sorts by score and never compares
    # native_score across items from different conditions (BM25 score vs. RRF score vs.
    # cross-encoder score are not commensurable) — input order is the only ranking signal used.

class Transcriber(Protocol):
    def transcribe(self, audio_path: str) -> ASRResult: ...

class AnswerGenerator(Protocol):           # M13: GroundedAnswerGenerator + LlamaCppBackend; default = NullAnswerGenerator
    def generate(self, query: str, passages: list[Chunk]) -> Answer: ...

class TextToSpeech(Protocol):              # M14: SapiTTS (Windows, offline); default = NullTTS
    def synthesize(self, text: str) -> bytes: ...
```

Because `BM25Retriever` and `DenseRetriever` both satisfy `Retriever`, and `Aggregator` accepts any `RankedChunk`-shaped input, each of the four evaluation conditions is defined by *which stages run*, not by a different implementation or a different aggregator: BM25-only and dense-only call a single `Retriever.retrieve()` directly into `Aggregator.aggregate()` — **no `Fuser`, no `Reranker`**; hybrid RRF additionally runs `Fuser.fuse()` first; hybrid RRF + reranking additionally runs `Reranker.rerank()` after fusion. See §9 for the exact per-condition stage sequence. No branching logic is duplicated per condition — only the set of stages invoked changes. `NullAnswerGenerator`/`NullTTS` are no-op implementations of their protocols so `query_pipeline` can run in retrieval-only mode before any real backend exists, and continue to run if a configured backend fails or is absent.

## 6. Query Filtering

- Optional filters, defined in `QueryFilters` (§5): `file_type`, `filename_pattern` (substring/glob), `folder_prefix`, `modified_after`/`modified_before`.
- **Mechanism**: applied as a post-retrieval metadata filter against an over-fetched candidate pool (not a pre-filtered BM25/FAISS subset). At personal-corpus scale this is simpler and avoids rebuilding or partitioning indexes per filter combination. Index-level pre-filtering is a future option only if corpus size ever makes over-fetching impractical.
- **Evaluation discipline**: filters are **disabled by default** in the four primary ablation conditions (BM25 / dense / hybrid / hybrid+rerank). A filtered-retrieval run is a distinct, separately configured and separately reported condition (`configs/eval/filtered_retrieval.yaml`) — it is never silently mixed into the primary comparison matrix in §9.

## 7. Indexing & Retrieval Data Flow

**Indexing (offline, user-triggered or scheduled):**
1. `scanner` walks configured roots → computes SHA-256 `content_hash` per file → diffs against previously stored hashes → emits new/changed/deleted file list. This diff is the *only* indexing mode — incremental by default, not optional; full rebuild is a separate, explicit operation.
2. Matching `*_loader` extracts raw text + structural metadata per file. If a PDF's extracted text is implausibly sparse relative to its page count, it is marked `needs_ocr=True` and skipped with a logged warning — OCR itself is out of scope for v1 (§11).
3. `chunker` splits into overlapping `Chunk`s, tagged with offsets/page numbers; `chunk_id` is computed per §5's formula.
4. Chunks fan out to `bm25_index` (tokenize + add, persisted as plain JSON — never pickled, §11), `dense_index` (embed via sentence-transformers + add to FAISS, persisted via FAISS's own native I/O), and the sqlite `store` (id → text/path/mtime/offset).
5. Changed files: because `chunk_id` incorporates `content_hash`, a content edit produces entirely new chunk_ids; the old chunk_ids (under the previous content_hash) are deleted from both indexes before the new ones are inserted. Deleted files: all their chunk_ids are purged. This fully resolves index-update semantics — no separate soft-delete design is needed.

**Query (interactive):**
1. Voice path: audio → `whisper_transcriber` → ASR transcript, stored separately from any typed text. Typed path: text used as-is.
2. Query text → `BM25Retriever.retrieve(k≈100)` and `DenseRetriever.retrieve(k≈100)`, run concurrently (independent, no shared state).
3. `fusion.fuse()` → RRF over the two rank lists → candidate pool (e.g. top 50).
4. `reranker.rerank()` cross-encodes query+chunk for that pool → ranked chunk list.
5. If `QueryFilters` were supplied, apply them now against the ranked chunk list's underlying metadata.
6. `aggregation.aggregate()` deduplicates to a ranked **document** list via first-occurrence (§8), attaching each doc's `supporting_passage`. This document+passage list is the pipeline's primary output and is returned to the API/UI regardless of RAG/TTS availability.
7. Optionally, if an `AnswerGenerator` backend is configured: `generate()` produces a grounded answer citing specific chunks/files; if a `TextToSpeech` backend is configured: `synthesize()` renders it to audio. Either stage being unavailable or failing must not block steps 1–6's results from reaching the UI.

**Evaluation (offline, separate from the interactive app):** loads the frozen `corpus_manifest` + document-level `qrels`, replays every `QueryRecord` (both `typed_text` and `asr_transcript`) through each of the four conditions, aggregates each run's chunk output to document rankings (§8), computes nDCG@10/MRR/Recall@{1,5,10} plus bootstrap confidence intervals via `ranx`, and writes results + the full resolved config (model names/revisions, corpus hash, git commit) to a timestamped, append-only results directory.

## 8. Chunk-to-Document Aggregation for Evaluation

This section exists because retrieval naturally produces chunk-level rankings, but the primary relevance judgments are document-level — the two must be reconciled by one fixed rule, applied identically everywhere metrics are computed.

- **Rule**: given a rank-sorted chunk list — from a single `Retriever` (BM25-only/dense-only), from `Fuser.fuse()` (hybrid RRF), or from `Reranker.rerank()` (hybrid RRF + reranking) — deduplicate to documents by **first occurrence**, preserving the input's existing order: the first chunk seen for a `doc_id` is that document's representative, carrying its rank forward as the document's rank. Later chunks from the same document are dropped from the ranking (not discarded entirely — see below). The aggregator never re-sorts by score before deduplicating, since `RetrievalResult`/`FusedResult`/`RerankedResult` scores are not on comparable scales (§5) — only the already-established input order is trusted.
- **Supporting passage**: the winning chunk per document is retained as `AggregatedDocResult.supporting_passage` — used for UI display and RAG grounding, but never fed into nDCG/MRR/Recall computation itself. This keeps "what justified this result" visible without conflating it with "how we scored this result."
- **Everything downstream of fusion/reranking in evaluation operates on `AggregatedDocResult` lists, not raw chunk lists** — `ranx` is given document rankings against document-level `qrels`, consistently across all four conditions and both query sources.

## 9. Experimental Evaluation Architecture

- **Fixed corpus contract**: `corpus_manifest.json` pins the exact file set + content hashes used for every ablation. Any run against a different manifest is a different experiment, never silently comparable.
- **Condition matrix**: 4 retrieval conditions × 2 query sources (typed, whisper) = 8 runs minimum, all scored against the same document-level `qrels.tsv`, joined via `intent_id`.
- **Condition pipelines** (each condition is a different subset of the same stages, enabled/bypassed through configuration — not a separate implementation; see §5's `Retriever`/`Fuser`/`Reranker`/`Aggregator` protocols):
  - *BM25-only*: `BM25Retriever.retrieve()` → `Aggregator.aggregate()`. No fusion, no reranking.
  - *Dense-only*: `DenseRetriever.retrieve()` → `Aggregator.aggregate()`. No fusion, no reranking.
  - *Hybrid RRF*: `BM25Retriever.retrieve()` + `DenseRetriever.retrieve()` → `Fuser.fuse()` → `Aggregator.aggregate()`. No reranking.
  - *Hybrid RRF + reranking*: `BM25Retriever.retrieve()` + `DenseRetriever.retrieve()` → `Fuser.fuse()` → `Reranker.rerank()` → `Aggregator.aggregate()`.

  BM25-only and dense-only never pass through `Fuser` or `Reranker` — a single retriever's output goes straight to aggregation, it is not routed through fusion machinery built for two ranked lists.
- **Query/intent linkage**: `QueryRecord.intent_id` is the only valid key for scoring — a typed query and its spoken counterpart are scored against the identical `(intent_id, doc_id)` qrel rows; judgments are written once per intent, never duplicated per query source.
- **Pooling for judgment**: before manual judging, build the qrel pool as the union of top-k **document-level** results across all 4 retrieval conditions **and both query sources** (typed queries and Whisper-transcribed spoken queries) — 8 ranked document lists per intent feed one pool. This ensures a document retrieved by only one condition, or only via the spoken-query path, is not excluded from judgment. See §15 for the full blind-judging protocol.
- **ASR error logging**: `run_ablation` records, per query, the `reference_transcript`, the `asr_transcript`, their diff, and WER, so retrieval-score deltas between typed/spoken can be attributed to specific transcription errors rather than treated as unexplained noise.
- **Reproducibility logging**: every run writes resolved config (embedding model + revision, cross-encoder model + revision, whisper model size, chunking params, RRF constant, FAISS index type, git commit hash) alongside its metrics output. No run overwrites a previous one.
- **Confidence intervals**: per-query metric values are bootstrap-resampled (e.g. 10,000 resamples) to produce confidence intervals per condition, reported alongside point estimates — this is now a required part of `eval/report.py`'s output, not an optional caveat.
- **No fabrication guardrail**: `run_ablation` should fail loudly (not fall back to mock scores) if any model/index/qrel file is missing, rather than letting a partial run produce misleading numbers.

## 10. Research Pitfalls

1. **Judge bias**: if the same person writes queries and judges relevance, there's a strong temptation to judge in favor of whichever system "should" win. Mitigated by the blind pooled judging protocol in §15.
2. **ASR confound**: a transcription error changes the *effective query*, not just adds noise to a fixed one — treat typed-vs-spoken as evaluating different (related) queries, not the same query with added noise. This is why `reference_transcript`, `asr_transcript`, and `typed_text` are three separate fields (§5), never merged.
3. **Non-determinism from ANN search**: at personal-corpus scale (thousands, not millions of chunks), use exact search (`IndexFlatIP`) rather than IVF/HNSW — removes an uncontrolled variable from the retrieval comparison itself.
4. **Sparse-judgment instability**: nDCG/Recall on ~50–100 queries have wide confidence intervals; bootstrap CIs (§9) are required precisely to avoid overclaiming significance between close conditions.
5. **Reranker domain mismatch**: a pretrained cross-encoder (e.g. ms-marco) is zero-shot on personal documents — valid to use, but should be reported as a limitation, not silently treated as in-domain.
6. **Multiple comparisons**: 8 run combinations on a small query set invites cherry-picking the best cell; report the full matrix, not just the best condition.
7. **Aggregation sensitivity**: first-occurrence document aggregation (§8) means a document's score depends on its *best* chunk only — a system that surfaces many mediocre chunks for a document gets no credit for breadth. This is an accepted, stated trade-off (simplicity and determinism over a more complex score-combination rule), not an oversight.

## 11. Implementation Scope (v1)

- **Loaders**: PDF, DOCX, PPTX, TXT only. This is a stated scope boundary, not an implicit gap.
- **OCR deferred**: scanned/image-only PDFs are detected (extracted character count implausibly low relative to page count) and marked `needs_ocr=True`, skipped with a logged warning rather than silently indexed as empty. OCR implementation itself is out of scope for v1.
- **Incremental indexing is the only indexing mode**, driven by the `content_hash` diff (§7). Full rebuild is a separate, explicit operation, not the default path.
- **No unsafe deserialization**: the BM25 index is never persisted via Python `pickle` of the `BM25Okapi` object — loading a tampered or corrupted pickle file can execute arbitrary code. Instead, the tokenized corpus is persisted as plain JSON and the `BM25Okapi` object is reconstructed from it at load time. FAISS indexes use their own native serialization (`faiss.write_index`/`read_index`), which is not pickle-based and is already safe. The sqlite metadata store carries no deserialization risk.

## 12. LLM and TTS

- `AnswerGenerator` and `TextToSpeech` protocols are defined now (§5). **No implementation exists until M13/M14** (§13) — this is a deliberate sequencing decision, not a gap.
- Both default to no-op implementations (`NullAnswerGenerator`, `NullTTS`) so the retrieval pipeline runs standalone from day one (§4's module boundary rule, enforced end-to-end).
- Backend selection is config-driven (e.g. `rag.backend: "none" | "local_llamacpp" | "cloud_api"`), defaulting to `"none"`. The interfaces are deliberately backend-agnostic so a local llama.cpp/Ollama-served model (or a local TTS engine) can satisfy them later without interface changes.
- Switching to a cloud backend for either is an explicit, named config value — never a silent fallback when a local backend is unavailable (§14).
- **Model in use (verified):** Qwen2.5-1.5B-Instruct, Q4_K_M GGUF (~1.1 GB), run locally through llama-cpp-python with temperature 0. Measured on CPU: roughly 8–40 s per answer at `max_passages: 3`, plus queueing when requests overlap.
- **Grounding check (added after real testing):** the 1.5B model sometimes ignores the excerpts and answers from its training data. It may cite nothing, or emit list numbering such as `[1] … [2] …` that looks like citations. An answer therefore counts as *grounded* only if it (a) cites at least one supplied passage **and** (b) at least 35% of its content words occur in the passages. Measured on this corpus: grounded answers 68–71%, a general-knowledge answer 5%. Ungrounded answers are flagged (`grounded: false`). The React UI holds them behind a warning and never speaks them; `/search`, which the Streamlit fallback uses, withholds them entirely. This is a heuristic safeguard, not a guarantee of correctness.
- **Prompt:** the citation and length rules are restated at the end of the user message, where small models follow them most reliably. Answers are capped at 200 tokens. Measured: about 3× faster, with far more consistent citing.
- **Concurrency:** llama.cpp is not thread-safe, and overlapping generations crashed the API process (a native `GGML_ASSERT`). Generations are serialized with a lock. A superseded request cannot be interrupted and still finishes in the background.

## 13. Development Milestones (dependency order)

1. **M0** — Project scaffolding, config system, logging, test skeleton.
2. **M1** — Ingestion: loaders + scanner with SHA-256 hashing + mtime capture (no model dependencies, fully unit-testable).
3. **M2** — Chunking, including the deterministic `chunk_id` formula (depends on M1's `Document`).
4. **M3** — BM25 index + retriever, persisted as plain tokenized JSON (no pickle) (first end-to-end searchable slice).
5. **M4** — Dense index + retriever via FAISS, native serialization (independent of M3, parallelizable work).
6. **M5** — RRF fusion over M3+M4 outputs.
7. **M6** — Cross-encoder reranker over M5's candidate pool.
8. **M7** — Chunk-to-document aggregation (§8), accepting the output of whichever retrieval stages are enabled for the active condition (a single retriever's direct output for BM25-only/dense-only, or the fused/reranked output for the hybrid conditions, §9) + optional query filters (§6) applied before aggregation.
9. **M8** — Eval harness v1 (ranx metrics wired to all four conditions, scored on aggregated document rankings, on a small seed set) — the core research loop should exist *before* ASR/RAG/UI, since it's the actual deliverable.
10. **M9** — ASR integration + `reference_transcript`/`asr_transcript`/`typed_text` separation in the data model.
11. **M10** — Eval harness v2: typed-vs-spoken comparison, WER logging against `reference_transcript`.
12. **M11** — Bootstrap confidence intervals added to `eval/report.py`.
13. **M12** — FastAPI backend exposing retrieval-only search (can start incrementally as early as M3; must work with rag/tts backend = none).
14. **M13** — RAG answer generation (backend choice from §18 resolved here; interface already fixed).
15. **M14** — TTS output (backend choice from §18 resolved here; interface already fixed).
16. **M15** — Streamlit UI (depends on M12's API contracts).
17. **M16** — Full 50–100 query dataset via the paired collection protocol (§15), plus blind pooled qrels (qrel authoring can start in parallel as early as M8).
18. **M17** — Polish, docs, packaging.
19. **M18** — "Jarvis" React frontend (added after M17 at the user's request). React + TypeScript + Vite app served by the API at `/app`, with live transcription: the browser streams 16 kHz PCM over `/ws/transcribe`, a fast preview model (`asr.preview_model`, default `tiny.en`) returns partial captions while the user speaks, and the configured ASR model (`asr.model`, `small.en`) produces the final transcript that is searched. Partial captions are UI feedback only and never enter retrieval or evaluation (§9, §10). Live audio is held in memory only, capped by `asr.max_live_seconds`, and never written to disk (§14). The Streamlit UI (M15) is retained unchanged as the fallback, and the API works whether or not the React build exists.

## 14. Privacy, Security, and Local-File Access

- Original files are **read-only** inputs: scanner opens with read-mode handles only; nothing in the pipeline ever writes to a path inside a configured document root.
- The index (`data/index/`) stores path references, hashes, and *extracted* text/vectors — never a copy of the original file — and is treated as fully rebuildable/disposable.
- Scanner is sandboxed to explicitly configured root directories; symlinks resolving outside configured roots are refused, not silently followed.
- Recorded audio queries are transient by default — deleted after transcription unless the user explicitly opts in to retain them (e.g. for building the eval dataset).
- **Local processing is the default for every optional stage.** Sending document content to a cloud API (for RAG or TTS) requires an explicit, named config value (e.g. `rag.backend: "cloud_api"`) set by the user — never a silent fallback when a local backend is absent or fails. Absence of a configured backend means "skip the stage," never "try the cloud instead."
- FastAPI binds to `localhost` only by default; no auth is added for the single-local-user case, but this assumption is explicit, not a default that leaks in later.
- Logging must not include raw document text or full transcripts at default (INFO) level — only ids, hashes, scores, and timings. Content-bearing logs are opt-in at DEBUG only.
- No unsafe deserialization of persisted indexes (§11) — a tampered index file cannot execute code on load.
- sentence-transformers/faster-whisper models are pulled from Hugging Face Hub on first run — air-gapped pre-caching remains an open item (§18).
- No API keys/credentials are required by this architecture as long as the default local-only backends are used; a cloud LLM/TTS choice reopens this section's guarantees and must be called out to the user at configuration time, not discovered later.

## 15. Research Design Protocol

**Paired query collection:**
1. Author a set of query intents (the thing being searched for, independent of phrasing).
2. For each intent, write a canonical typed query (`typed_text`).
3. Record a spoken reading of that intent — reading the typed query aloud is the primary collection method (cleanest WER signal); natural paraphrase is permitted as a secondary, explicitly labeled variant, not mixed silently with the verbatim set.
4. A human transcribes the recording verbatim as `reference_transcript` — this is independent of `typed_text` and is the ground truth for WER.
5. Run `faster-whisper` on the recording to produce `asr_transcript`.
6. Compute WER as edit_distance(`reference_transcript`, `asr_transcript`) / len(`reference_transcript`), logged per query (§9).

**Approved deviation (2026-11-22, user decision): synthetic speech.** The author could not record every query, so steps 3–4 are replaced for the whole set by text-to-speech: Windows SAPI reads each `typed_text` verbatim, alternating two voices (Microsoft David and Zira), and `reference_transcript` is the exact synthesizer input, which is genuine ground truth because the synthesizer reads its input verbatim. This follows the TTS-then-ASR construction of Spoken SQuAD (Lee et al., 2018). Every row records `speech_source` (`tts:sapi:<voice>`); `eval/synthesize_spoken_queries.py` never overwrites an existing recording, so human recordings can still be added. **Limitation the report must state:** synthetic speech is cleaner and more regular than human speech, so measured WER underestimates real-user WER (measured: 1.6% corpus WER with `small.en`).

**Approved query scope (2026-11-22, decided before any retrieval run):** from the author's 100-query list, categories asking by filename (1, 6), by date (7) or by unsupported file type (8), and one comparison request (q095), are excluded as outside the content-retrieval task; 59 intents remain, keeping the author's original numbering. Intents for which judging finds no relevant document are dropped, since their metrics are undefined.

**Blind pooled relevance judging:**
1. Run all 4 primary retrieval conditions (BM25-only, dense-only, hybrid RRF, hybrid RRF + reranking) on **both** the typed-query set and the Whisper-transcribed spoken-query set — 8 ranked document lists per intent after §8's aggregation.
2. Build the judgment pool per intent as the union of top-k **document-level** results across all 4 conditions × both query sources. A document surfaced only by, e.g., dense retrieval on the spoken variant — and by nothing else — must still appear in the pool and be judged.
3. Present the pool to the judge shuffled, with no system/rank/condition/query-source labels attached.
4. The judge assigns one relevance grade per `(intent_id, doc_id)`.
5. These judgments are the `qrels` used for **both** the typed-query run and the spoken-query run of the same intent — no separate judging pass per query source, consistent with §9's intent-based join.

## 16. Recommended Defaults (with trade-offs)

| Choice | Default | Why / trade-off |
|---|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | CPU-fast, 384-dim, good enough for corpora of hundreds–thousands of chunks. `bge-small`/`e5-small` trade latency for a quality bump — worth an ablation later, not a v1 default. |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Standard, well-benchmarked zero-shot reranker, cheap enough to run on CPU over top-50 candidates. |
| FAISS index | `IndexFlatIP` (exact, normalized vectors = cosine) | Corpus is small enough that exact search is feasible; removes ANN approximation as a confound in the research comparisons. Revisit only if corpus reaches ~100k+ chunks. |
| Whisper model | `faster-whisper` `small` (English: `small.en`) | `base` is faster but higher-error; since ASR-error impact is itself a research question, `small` gives a more realistic, still CPU-feasible error profile. |
| Whisper VAD filter | on (`vad_filter=True`) | Without it, Whisper transcribes silence as "You" (observed), which would then be searched. The filter strips non-speech before decoding. This is part of the ASR configuration the evaluation measures, so it must be recorded with results and held constant across runs. |
| Chunk size | ~300 tokens, ~15–20% overlap, boundary-aware | Smaller chunks sharpen retrieval precision/reranking but fragment RAG context and inflate index size; larger chunks preserve context but dilute term/embedding signal. Expose as config. |
| RRF constant | `k = 60` | Standard value from the original RRF paper (Cormack et al.); exposed as config, not hardcoded. |
| Fusion pool size | top 50–100 per retriever → fuse → rerank top 20 → aggregate → display top 10 | Balances recall against reranker cost. |
| Metadata store | sqlite | BM25/FAISS only store ids, so some id→text/path store is required; sqlite needs no server process and no setup. |
| Document identity | SHA-256 of normalized absolute path | Deterministic, stable across re-scans; a rename is treated as a new document, by design (§5). |
| Index persistence | plain JSON (BM25), native FAISS I/O, sqlite | No pickle anywhere in the persisted-index path (§11, §14). |

## 17. Initial Dependencies

```
Core:       python 3.12.10 (pinned interpreter), fastapi, uvicorn, streamlit, pydantic
Ingestion:  pymupdf, python-docx, python-pptx
Retrieval:  rank-bm25, sentence-transformers, faiss-cpu
ASR:        faster-whisper
Eval:       ranx, pandas, pytest
Metadata:   sqlite3 (stdlib)
Config:     pyyaml   # added during M0 for YAML-based config loading (§3); not in the
                      # original stack list, but required by the chosen configs/*.yaml format
Frontend:   Node.js 20.19+, react, react-dom, framer-motion; dev: vite, typescript, vitest,
            @testing-library/react, jsdom   # M18; Streamlit remains for the fallback UI
```

`RAG answer generation` uses `llama-cpp-python` (install from the prebuilt wheel index on Windows; the sdist exceeds the 260-char path limit). `TTS` uses Windows SAPI through PowerShell and needs no package.

**Interpreter**: CPython **3.12.10 only** — `pyproject.toml` pins `requires-python = ">=3.12.10,<3.13"`. All experiments must be run on this interpreter so results stay reproducible; a different minor version is a different environment and must be recorded as such in run metadata (§9).

The list above is the full planned stack. `pyproject.toml` **declares and installs these incrementally, milestone by milestone**, rather than all at once, keeping early milestones installable and testable without the heavy ML stack. Declared so far: `pyyaml` (M0 config), `pymupdf`/`python-docx`/`python-pptx` (M1 loaders). Each remaining package is added at the milestone that first uses it: `rank-bm25` (M3), `sentence-transformers` + `faiss-cpu` (M4), `ranx` + `pandas` (M8), `faster-whisper` (M9), `fastapi` + `uvicorn` + `pydantic` (M12), `streamlit` (M15).

## 18. Remaining Open Items

These are the decisions genuinely left open after this revision — everything previously open about document identity, chunk-to-document scoring, index-update semantics, and judgment granularity has been resolved above.

1. ~~Which GGUF model to use~~ — **resolved**: Qwen2.5-1.5B-Instruct Q4_K_M, verified end to end (§12). It is downloaded locally and not shipped with the repo. A larger model would answer better and cite more reliably, but more slowly.
2. ~~Specific local TTS engine~~ — **resolved**: Windows SAPI (M14), offline and dependency-free. Non-Windows speech output remains unimplemented.
3. ~~Annotation tool for the human judge~~ — **resolved**: `eval/annotate.py` provides blind, append-only, resumable pooled judging, with the operational steps in `eval/collection_protocol.md` (M16).
4. **Phrasing-variation policy for spoken collection** — §15 recommends read-aloud-verbatim as primary with paraphrase as an explicitly separate secondary set; the exact proportion/use of the paraphrase set in final reporting isn't decided.
5. **Single-user, no-auth assumption** — stands as an explicit stated default (§14), not reopened by this revision.
6. **Offline/air-gapped model pre-caching** for Hugging Face Hub downloads — still open, not addressed by this round of decisions.
</content>
