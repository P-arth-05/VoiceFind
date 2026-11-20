# CLAUDE.md — VoiceFind Development Instructions

Permanent instructions for Claude Code while working on this project. These apply to every session, not just the current task.

## 2.1 Project Overview

VoiceFind is a local-first application for searching personal documents using natural-language voice queries (e.g. "find my OS notes on deadlocks"). It is also an ASR-robustness research project: it measures how Whisper transcription errors affect different retrieval strategies compared to typed queries on the same corpus.

Main components, in pipeline order:
- **Ingestion** — extract text/metadata from PDF, DOCX, PPTX, TXT files.
- **Chunking** — split extracted text into retrievable passages.
- **BM25 retrieval** — keyword search (`rank-bm25`).
- **Dense retrieval** — embedding search via `sentence-transformers` + FAISS.
- **RRF fusion** — combine BM25 and dense rankings.
- **Cross-encoder reranking** — rescore the fused candidate pool.
- **Whisper ASR** (`faster-whisper`) — transcribe spoken queries.
- **RAG answer generation** — optional, grounded answer over retrieved passages (not yet implemented, interface only).
- **TTS** — optional, spoken output of the answer (not yet implemented, interface only).

**Research objective**: evaluate BM25-only, dense-only, hybrid RRF, and hybrid RRF + reranking against each other, and typed queries against Whisper-transcribed spoken queries, using nDCG@10, MRR, Recall@{1,5,10} on a manually judged 50–100 query dataset. See `ARCHITECTURE.md` §9 and §15 for the full experimental design.

## 2.2 Source of Truth

- **`ARCHITECTURE.md`** — authoritative technical architecture, design decisions, data models, research methodology, and the milestone sequence. This is the design contract.
- **`CLAUDE.md`** (this file) — permanent development instructions and coding principles. Does not override `ARCHITECTURE.md`.
- **`TRACKER.md`** — current development status, completed work, and the chronological change log. Reflects *where the project actually is*, not what is planned.

**Before implementing any milestone, read the relevant section(s) of `ARCHITECTURE.md`.** Do not implement from memory or assumption.

**If an implementation decision would conflict with `ARCHITECTURE.md`, stop and explain the conflict to the user instead of silently changing the design.** Do not modify `ARCHITECTURE.md` to resolve the conflict yourself unless explicitly asked to.

## 2.3 Development Principles

- Follow the existing architecture and folder structure (`ARCHITECTURE.md` §3).
- Prefer modular, maintainable, testable code over clever or compact code.
- Use clear interfaces between ingestion, chunking, indexing, retrieval, evaluation, and application layers — match the `Retriever`/`Fuser`/`Reranker`/`Aggregator`/`Transcriber`/`AnswerGenerator`/`TextToSpeech` protocols already defined in `ARCHITECTURE.md` §5.
- Avoid unnecessary abstractions and premature optimization. Don't build for hypothetical future requirements.
- Keep configuration (`configs/*.yaml`) separate from application logic — no hardcoded model names, hyperparameters, or paths inside pipeline code.
- Use type hints and add documentation only where the *why* isn't obvious from the code itself.
- Do not introduce a new dependency without a clear, stated justification.
- Never hardcode secrets, API keys, or machine-specific paths.
- Keep original user documents read-only at all times — ingestion only reads and hashes; nothing in the pipeline writes to a configured document root.

## 2.4 Research Integrity

This is an academic research project, not just a software demo. Treat the evaluation harness with the same rigor as the application code.

- Preserve reproducibility across experiments: every eval run logs its resolved config (model names/revisions, chunking params, RRF constant, FAISS index type, git commit hash) per `ARCHITECTURE.md` §9.
- Keep evaluation datasets and relevance judgments consistent across all ablation conditions — the same corpus manifest and qrels, per `ARCHITECTURE.md` §9.
- **Never fabricate evaluation results, metrics, or experimental observations.** If a run didn't happen, say so — do not estimate, interpolate, or present a plausible-looking number as measured.
- **Never modify relevance judgments merely to improve reported scores.** Qrels are ground truth, not a tuning target.
- Ensure comparisons use equivalent datasets and configurations wherever the architecture requires it (e.g. all 4 retrieval conditions × both query sources scored against the same intent-level qrels).
- Record model versions, configuration, and experiment metadata alongside every result.
- Clearly distinguish measured results from assumptions, hypotheses, or expectations in any report or summary.
- Flag methodological weaknesses (see `ARCHITECTURE.md` §10 Research Pitfalls) instead of hiding them.

## 2.5 Privacy and Security

- Keep document processing local by default.
- Never send document contents to external services unless explicitly configured and authorized by the user (`ARCHITECTURE.md` §14) — absence of a local backend means skip the stage, never silently fall back to the cloud.
- Do not log raw document contents or sensitive query information unnecessarily — content-bearing logs are DEBUG-only, opt-in.
- Do not execute arbitrary content extracted from documents.
- Never persist indexes via Python `pickle` of a live object (unsafe deserialization) — see `ARCHITECTURE.md` §11 for the required persistence approach (plain JSON for BM25, native FAISS I/O, sqlite).
- Keep API access bound to localhost unless the architecture explicitly specifies otherwise.

## 2.6 Testing and Code Quality

- Write tests for important functionality alongside the implementation, not as an afterthought.
- Run relevant tests after making changes.
- **Do not claim tests passed unless they were actually executed and observed to pass in this session.**
- Handle errors explicitly; do not swallow exceptions silently.
- Keep code changes limited to the current milestone — do not implement ahead of where `TRACKER.md` says the project is.

## 2.7 Claude Code Working Protocol

Follow this workflow for every development task:

1. Read the relevant section(s) of `ARCHITECTURE.md` and the existing implementation before making changes.
2. Identify the exact files that need to be created or modified.
3. Briefly explain the implementation plan before substantial coding.
4. Implement only the requested task or the current milestone — nothing ahead of it.
5. Run relevant tests and verify the changes.
6. Inspect the final diff for unintended modifications.
7. **Update `TRACKER.md` before giving the final response.**
8. In the final response: summarize what was implemented, list the files created or modified, report test/verification results honestly, and mention any outstanding issues.

Additional rules:

- Do not jump ahead to future milestones.
- Do not mark a milestone Completed in `TRACKER.md` until its implementation and required verification are both done.
- Ask for clarification if an important architectural decision is ambiguous — do not guess on something `ARCHITECTURE.md` doesn't resolve.
- Do not modify `ARCHITECTURE.md` unless explicitly asked, or a genuine conflict requires discussing a change first.
- Keep the user informed at meaningful checkpoints without over-explaining routine steps.
