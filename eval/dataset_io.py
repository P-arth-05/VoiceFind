"""Evaluation dataset loading (ARCHITECTURE.md §9).

Everything here fails loudly rather than defaulting: a missing or malformed dataset file must
stop an experiment, never silently shrink it. A run against a partially-loaded corpus or an
incomplete qrel set would produce numbers that look valid and are not (§9's no-fabrication
guardrail).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from voicefind.common.types import QueryRecord, RelevanceJudgment, compute_content_hash
from voicefind.ingestion.scanner import is_indexable_document, list_documents


class DatasetError(RuntimeError):
    """Raised for any missing/inconsistent evaluation input."""


@dataclass
class CorpusManifest:
    """The frozen corpus contract: an exact file set plus content hashes. Two runs are only
    comparable if they share a manifest (§9)."""

    root: str
    documents: dict[str, str]  # relative path -> sha256 content hash

    def resolved_paths(self, base: Path) -> list[Path]:
        return [base / relative for relative in sorted(self.documents)]

    def verify(self, base: Path) -> None:
        """Confirm the corpus on disk is exactly the manifest: every entry present with its
        recorded hash, and no indexable document present that the manifest doesn't list.

        The extra-file check matters because evaluation indexes the whole root: a document
        added after freezing would otherwise change the corpus while every listed hash still
        matched."""
        problems: list[str] = []
        root = Path(base).resolve()
        on_disk = {path.relative_to(root).as_posix() for path in list_documents(root)}
        for extra in sorted(on_disk - set(self.documents)):
            problems.append(f"not in manifest: {extra}")

        for relative, expected in sorted(self.documents.items()):
            path = base / relative
            if not path.is_file():
                problems.append(f"missing: {relative}")
                continue
            actual = compute_content_hash(path)
            if actual != expected:
                problems.append(f"hash mismatch: {relative}")
        if problems:
            raise DatasetError(
                "Corpus does not match the manifest — this is a different corpus, so results "
                "would not be comparable. Problems: " + "; ".join(problems)
            )


def load_corpus_manifest(path: str | Path) -> CorpusManifest:
    payload = _load_json(path, "corpus manifest")
    try:
        documents = {str(k): str(v) for k, v in payload["documents"].items()}
        root = str(payload["root"])
    except (KeyError, TypeError, AttributeError) as error:
        raise DatasetError(f"Malformed corpus manifest at {path}: {error}") from error
    if not documents:
        raise DatasetError(f"Corpus manifest at {path} lists no documents")
    return CorpusManifest(root=root, documents=documents)


def write_corpus_manifest(
    path: str | Path,
    root: str | Path,
    paths: Iterable[Path] | None = None,
) -> CorpusManifest:
    """Freeze a corpus. With `paths` omitted, every indexable document under `root` is
    included; given `paths`, non-documents (lock files, unsupported types) are filtered out so
    the manifest can never list something the indexer would skip."""
    base = Path(root).resolve()
    candidates = list_documents(base) if paths is None else [Path(p).resolve() for p in paths]
    documents = {
        candidate.relative_to(base).as_posix(): compute_content_hash(candidate)
        for candidate in sorted(candidates)
        if candidate.is_file() and is_indexable_document(candidate)
    }
    manifest = CorpusManifest(root=base.as_posix(), documents=documents)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"root": manifest.root, "documents": manifest.documents}, indent=2),
        encoding="utf-8",
    )
    return manifest


def load_queries(path: str | Path) -> list[QueryRecord]:
    """Load queries.jsonl. Requires query_id, intent_id and typed_text on every row."""
    records: list[QueryRecord] = []
    seen: set[str] = set()

    for number, line in _iter_jsonl(path, "queries"):
        for required in ("query_id", "intent_id", "typed_text"):
            if not line.get(required):
                raise DatasetError(f"{path}:{number} is missing required field {required!r}")
        query_id = str(line["query_id"])
        if query_id in seen:
            raise DatasetError(f"{path}:{number} repeats query_id {query_id!r}")
        seen.add(query_id)

        records.append(
            QueryRecord(
                query_id=query_id,
                intent_id=str(line["intent_id"]),
                typed_text=str(line["typed_text"]),
                audio_path=_optional_str(line.get("audio_path")),
                reference_transcript=_optional_str(line.get("reference_transcript")),
                asr_transcript=_optional_str(line.get("asr_transcript")),
                asr_model=_optional_str(line.get("asr_model")),
            )
        )

    if not records:
        raise DatasetError(f"No queries found in {path}")
    return records


def load_qrels(path: str | Path) -> list[RelevanceJudgment]:
    """Load TREC-style qrels: `intent_id<TAB>doc_id<TAB>grade`, keyed by intent (§9)."""
    target = Path(path)
    if not target.is_file():
        raise DatasetError(f"Missing qrels file: {path}")

    judgments: list[RelevanceJudgment] = []
    seen: set[tuple[str, str]] = set()

    for number, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 3:
            raise DatasetError(
                f"{path}:{number} expected 'intent_id doc_id grade', got {len(parts)} fields"
            )
        intent_id, doc_id, grade_text = parts
        try:
            grade = int(grade_text)
        except ValueError as error:
            raise DatasetError(f"{path}:{number} grade {grade_text!r} is not an integer") from error
        if grade < 0:
            raise DatasetError(f"{path}:{number} grade {grade} is negative")

        key = (intent_id, doc_id)
        if key in seen:
            raise DatasetError(f"{path}:{number} repeats judgment for {key}")
        seen.add(key)
        judgments.append(RelevanceJudgment(intent_id=intent_id, doc_id=doc_id, grade=grade))

    if not judgments:
        raise DatasetError(f"No judgments found in {path}")
    return judgments


def check_queries_are_judged(
    queries: Iterable[QueryRecord],
    judgments: Iterable[RelevanceJudgment],
) -> None:
    """Every query's intent must have at least one judgment, otherwise its metrics are silently
    zero and the mean across queries is misleading."""
    judged = {judgment.intent_id for judgment in judgments}
    unjudged = sorted({q.intent_id for q in queries} - judged)
    if unjudged:
        raise DatasetError(
            "These query intents have no relevance judgments, so their scores would be "
            f"meaningless zeros: {', '.join(unjudged)}"
        )


def _iter_jsonl(path: str | Path, label: str):
    target = Path(path)
    if not target.is_file():
        raise DatasetError(f"Missing {label} file: {path}")
    for number, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            yield number, json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path}:{number} is not valid JSON: {error}") from error


def _load_json(path: str | Path, label: str) -> dict:
    target = Path(path)
    if not target.is_file():
        raise DatasetError(f"Missing {label} file: {path}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DatasetError(f"Malformed {label} at {path}: {error}") from error


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)
