"""Blind pooled relevance judging CLI (ARCHITECTURE.md §15, resolving §18 item 3).

Shows the judge one pooled document at a time with **no system, rank, or query-source label**,
and appends the grade to qrels. Judgments are keyed by `(intent_id, doc_id)` so a single
judgment serves both the typed and the spoken run of that intent (§9).

Deliberate properties:
- Append-only. Existing judgments are never rewritten by this tool; re-grading requires editing
  qrels by hand, which keeps "improve the score by changing the labels" from being a one-keystroke
  mistake (CLAUDE.md §2.4).
- Resumable. Already-judged pairs are skipped, so judging can stop and continue.
- The intent text is shown (the judge must know what was asked) but never which system found the
  document.

Usage:
    python -m eval.annotate --results <run_dir> --queries <queries.jsonl> --qrels <qrels.tsv>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.dataset_io import load_queries
from eval.pooling import DEFAULT_POOL_DEPTH, build_pool, missing_judgments, pool_coverage
from eval.report import load_results
from voicefind.indexing.store import ChunkStore

GRADE_HELP = """
Grades (ARCHITECTURE.md §8 uses graded relevance):
  0  not relevant
  1  partially relevant / related but not what was asked
  2  relevant - this is what the query was looking for
  o  open the file to read it (read-only; nothing is changed)
  s  skip for now (leave unjudged)
  q  save and quit
"""


def load_existing(qrels_path: Path) -> set[tuple[str, str]]:
    if not qrels_path.is_file():
        return set()
    judged: set[tuple[str, str]] = set()
    for line in qrels_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3 and not line.startswith("#"):
            judged.add((parts[0], parts[1]))
    return judged


def append_judgment(qrels_path: Path, intent_id: str, doc_id: str, grade: int) -> None:
    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    with qrels_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{intent_id}\t{doc_id}\t{grade}\n")


def describe_document(store: ChunkStore | None, doc_id: str) -> str:
    """What the judge sees about the candidate: its name and a text sample, never its rank or
    which system retrieved it."""
    if store is None:
        return f"document {doc_id}"

    document = store.get_document(doc_id)
    if document is None:
        return f"document {doc_id} (not in the store — index may be stale)"

    chunks = store.chunks_for_document(doc_id)
    sample = chunks[0].text[:600] if chunks else "(no extracted text)"
    pages = f", {document.page_count} pages" if document.page_count else ""
    return f"{Path(document.path).name} ({document.filetype}{pages})\n  {document.path}\n\n{sample}"


def open_document(store: ChunkStore | None, doc_id: str) -> None:
    """Open the file in its default viewer. Viewing only: nothing in the corpus is written."""
    document = store.get_document(doc_id) if store is not None else None
    if document is None:
        print("(cannot open: pass --store so the tool knows where the file is)")
        return
    try:
        if sys.platform == "win32":
            import os

            os.startfile(document.path)  # noqa: S606 - a local file the user chose to index
        else:
            import subprocess

            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.run([opener, document.path], check=False)
    except OSError as error:
        print(f"(could not open {document.path}: {error})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind pooled relevance judging")
    parser.add_argument("--results", required=True, help="ablation run directory or results.json")
    parser.add_argument("--queries", required=True, help="queries.jsonl")
    parser.add_argument("--qrels", required=True, help="qrels.tsv to append to")
    parser.add_argument("--store", default=None, help="optional sqlite store, to show document text")
    parser.add_argument("--depth", type=int, default=DEFAULT_POOL_DEPTH)
    parser.add_argument("--stats-only", action="store_true", help="print pool stats and exit")
    args = parser.parse_args(argv)

    payload = load_results(args.results)
    pools = build_pool(payload, depth=args.depth)
    coverage = pool_coverage(pools)

    print(f"Pool: {coverage['documents']} documents across {coverage['intents']} intents")
    print(
        f"  {coverage['unique_to_one_run']} found by only one condition/source "
        "(these are exactly what single-system pooling would have missed)"
    )
    print(f"  mean pool size: {coverage['mean_pool_size']:.1f}")
    if args.stats_only:
        return 0

    intents = {record.intent_id: record for record in load_queries(args.queries)}
    qrels_path = Path(args.qrels)
    judged = load_existing(qrels_path)
    pending = missing_judgments(pools, judged)

    print(f"  {len(judged)} already judged, {len(pending)} to go")
    if not pending:
        print("Nothing left to judge.")
        return 0
    print(GRADE_HELP)

    store = ChunkStore(args.store) if args.store else None
    try:
        for position, entry in enumerate(pending, start=1):
            query = intents.get(entry.intent_id)
            asked = query.typed_text if query else "(unknown query)"

            print("-" * 72)
            print(f"[{position}/{len(pending)}] intent: {entry.intent_id}")
            print(f"query asked: {asked}")
            print()
            print(describe_document(store, entry.doc_id))
            print()

            grade = _prompt_grade()
            while grade == "open":
                open_document(store, entry.doc_id)
                grade = _prompt_grade()
            if grade == "quit":
                print("Saved. Re-run to continue.")
                return 0
            if grade == "skip":
                continue

            append_judgment(qrels_path, entry.intent_id, entry.doc_id, grade)
    finally:
        if store is not None:
            store.close()

    print("All pooled documents judged.")
    return 0


def _prompt_grade() -> int | str:
    while True:
        try:
            answer = input("grade [0/1/2/o/s/q]: ").strip().lower()
        except EOFError:
            return "quit"
        if answer in ("0", "1", "2"):
            return int(answer)
        if answer == "o":
            return "open"
        if answer == "s":
            return "skip"
        if answer == "q":
            return "quit"
        print("Enter 0, 1, 2, o (open), s (skip) or q (quit).")


if __name__ == "__main__":
    raise SystemExit(main())
