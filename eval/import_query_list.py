"""Import a human-written query list into eval/dataset/queries.jsonl (collection protocol §2).

The input is a Markdown list grouped under numbered category headings:

    ### 2. Content-based searches
    * Find me notes that explain biodiversity and its conservation.

Queries are numbered 1..N in file order, so `q017` is always the 17th line the author wrote and
any row can be traced back to the source list. Scope exclusions are applied by **category or
query number decided before any retrieval run** and are printed with their reason; nothing is
excluded based on results. Each kept row carries its category for per-category reporting.

Usage:
    python -m eval.import_query_list Untitled-1.txt --out eval/dataset/queries.jsonl \
        --exclude-category 1 --exclude-category 6 --exclude-query 95 ...
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^#{1,6}\s*(\d+)\\?\.\s*(.+?)\s*$")
_BULLET = re.compile(r"^\s*[*\-]\s+(.+?)\s*$")


class QueryListError(ValueError):
    pass


@dataclass(frozen=True)
class ListedQuery:
    number: int
    category_number: int
    category: str
    text: str


def parse_query_list(text: str) -> list[ListedQuery]:
    queries: list[ListedQuery] = []
    category_number, category = None, None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            category_number, category = int(heading.group(1)), heading.group(2)
            continue
        if line.lstrip().startswith("|"):
            continue  # summary tables are not queries
        bullet = _BULLET.match(line)
        if bullet:
            if category is None:
                raise QueryListError(f"Query before any category heading: {bullet.group(1)!r}")
            queries.append(ListedQuery(len(queries) + 1, category_number, category, bullet.group(1)))
    if not queries:
        raise QueryListError("No queries found")
    return queries


def select(
    queries: Sequence[ListedQuery],
    exclude_categories: set[int],
    exclude_queries: set[int],
) -> tuple[list[ListedQuery], list[tuple[ListedQuery, str]]]:
    kept, dropped = [], []
    for query in queries:
        if query.category_number in exclude_categories:
            dropped.append((query, f"category {query.category_number} ({query.category}) out of scope"))
        elif query.number in exclude_queries:
            dropped.append((query, "excluded by number (not a retrieval request)"))
        else:
            kept.append(query)
    return kept, dropped


def to_rows(queries: Sequence[ListedQuery]) -> list[dict]:
    return [
        {
            "query_id": f"q{query.number:03d}",
            "intent_id": f"i{query.number:03d}",
            "typed_text": query.text,
            "category": query.category,
        }
        for query in queries
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-category", type=int, action="append", default=[])
    parser.add_argument("--exclude-query", type=int, action="append", default=[])
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; refusing to overwrite without --force")

    queries = parse_query_list(args.source.read_text(encoding="utf-8"))
    kept, dropped = select(queries, set(args.exclude_category), set(args.exclude_query))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in to_rows(kept):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{len(queries)} queries read, {len(kept)} kept, {len(dropped)} excluded")
    for query, reason in dropped:
        print(f"  q{query.number:03d}  {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
