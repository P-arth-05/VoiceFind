"""Judgment pool construction (ARCHITECTURE.md §9, §15).

The pool is the union of top-k **document-level** results across all four retrieval conditions
AND both query sources (typed + Whisper transcript). Pooling from fewer sources would silently
exclude documents that only one condition — or only the spoken path — can find, and those
documents would then count as non-relevant for every system (§9).

Candidates are presented shuffled and unlabeled: the judge must not see which system or query
source produced a document, or which rank it held (§15).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

DEFAULT_POOL_DEPTH = 10
# Fixed so the same inputs always yield the same judging order — a reviewer must be able to
# reconstruct exactly what the judge saw.
DEFAULT_SHUFFLE_SEED = 20261120


@dataclass
class PoolEntry:
    intent_id: str
    doc_id: str
    # Provenance is recorded for auditing but withheld from the judge at judging time.
    found_by: set[str] = field(default_factory=set)

    def as_dict(self) -> dict:
        return {
            "intent_id": self.intent_id,
            "doc_id": self.doc_id,
            "found_by": sorted(self.found_by),
        }


def build_pool(
    payload: dict,
    depth: int = DEFAULT_POOL_DEPTH,
    seed: int = DEFAULT_SHUFFLE_SEED,
) -> dict[str, list[PoolEntry]]:
    """Build per-intent pools from an ablation run's stored rankings.

    `payload` is the results.json written by `run_ablation`. Every condition x query-source
    ranking present contributes its top `depth` documents.
    """
    pools: dict[str, dict[str, PoolEntry]] = {}

    for result in payload.get("results", []):
        source_label = f"{result['condition']}/{result['query_source']}"
        for intent_id, doc_ids in (result.get("rankings") or {}).items():
            per_intent = pools.setdefault(intent_id, {})
            for doc_id in doc_ids[:depth]:
                entry = per_intent.setdefault(doc_id, PoolEntry(intent_id, doc_id))
                entry.found_by.add(source_label)

    rng = random.Random(seed)
    shuffled: dict[str, list[PoolEntry]] = {}
    for intent_id in sorted(pools):
        entries = [pools[intent_id][doc_id] for doc_id in sorted(pools[intent_id])]
        rng.shuffle(entries)
        shuffled[intent_id] = entries
    return shuffled


def pool_coverage(pools: dict[str, list[PoolEntry]]) -> dict:
    """Summary stats, including how many documents only one run found — a high number means
    pooling from a single condition would have missed a lot."""
    all_entries = [entry for entries in pools.values() for entry in entries]
    if not all_entries:
        return {"intents": 0, "documents": 0, "unique_to_one_run": 0, "mean_pool_size": 0.0}

    return {
        "intents": len(pools),
        "documents": len(all_entries),
        "unique_to_one_run": sum(1 for entry in all_entries if len(entry.found_by) == 1),
        "mean_pool_size": len(all_entries) / len(pools),
    }


def missing_judgments(
    pools: dict[str, list[PoolEntry]],
    judged: set[tuple[str, str]],
) -> list[PoolEntry]:
    """Pool entries with no judgment yet, in judging order."""
    return [
        entry
        for entries in pools.values()
        for entry in entries
        if (entry.intent_id, entry.doc_id) not in judged
    ]
