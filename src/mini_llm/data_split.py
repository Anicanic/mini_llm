"""Stable hash-based train/validation/test split with contamination checks."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from mini_llm.data_manifest import InternalDocument
from mini_llm.deduplication import simhash, hamming


@dataclass
class SplitConfig:
    train: float = 0.995
    validation: float = 0.004
    test: float = 0.001
    seed: str = "mini_llm_split_v2"
    near_dup_hamming: int = 3

    def __post_init__(self) -> None:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split ratios must sum to 1.0, got {total}")


@dataclass
class SplitResult:
    train: list[InternalDocument]
    validation: list[InternalDocument]
    test: list[InternalDocument]
    assignments: dict[str, str]
    contamination_pairs: list[tuple[str, str, str, str]] = field(default_factory=list)


def _bucket(doc_id: str, seed: str) -> float:
    h = hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()
    # Use 64 bits -> [0, 1)
    return int(h[:16], 16) / float(1 << 64)


def assign_split(doc_id: str, cfg: SplitConfig) -> str:
    x = _bucket(doc_id, cfg.seed)
    if x < cfg.train:
        return "train"
    if x < cfg.train + cfg.validation:
        return "validation"
    return "test"


def split_documents(
    docs: Iterable[InternalDocument],
    cfg: SplitConfig | None = None,
    duplicate_groups: list[list[str]] | None = None,
) -> SplitResult:
    """Assign splits; force entire duplicate groups into one split (by best id)."""
    cfg = cfg or SplitConfig()
    docs_list = list(docs)
    by_id = {d.id: d for d in docs_list}

    # Map each id to canonical group representative (lexicographically smallest id)
    group_of: dict[str, str] = {}
    if duplicate_groups:
        for g in duplicate_groups:
            if not g:
                continue
            rep = min(g)
            for i in g:
                group_of[i] = rep
    for d in docs_list:
        group_of.setdefault(d.id, d.id)

    # Assign split by group representative id
    group_split: dict[str, str] = {}
    for rep in set(group_of.values()):
        group_split[rep] = assign_split(rep, cfg)

    buckets: dict[str, list[InternalDocument]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    assignments: dict[str, str] = {}
    for d in docs_list:
        split = group_split[group_of[d.id]]
        assignments[d.id] = split
        buckets[split].append(d)

    for k in buckets:
        buckets[k].sort(key=lambda d: d.id)

    contamination = check_split_contamination(
        buckets["train"],
        buckets["validation"],
        hamming_threshold=cfg.near_dup_hamming,
    )
    return SplitResult(
        train=buckets["train"],
        validation=buckets["validation"],
        test=buckets["test"],
        assignments=assignments,
        contamination_pairs=contamination,
    )


def check_split_contamination(
    train: list[InternalDocument],
    validation: list[InternalDocument],
    hamming_threshold: int = 3,
) -> list[tuple[str, str, str, str]]:
    """Return (train_id, val_id, train_source, val_source) near-dup pairs across splits."""
    if not train or not validation:
        return []
    train_fp = [(d, simhash(d.text)) for d in train]
    val_fp = [(d, simhash(d.text)) for d in validation]
    pairs: list[tuple[str, str, str, str]] = []
    # Exact text match first
    train_text = {d.text: d for d in train}
    for vd in validation:
        if vd.text in train_text:
            td = train_text[vd.text]
            pairs.append((td.id, vd.id, td.source, vd.source))
    # Near duplicates (O(n*m) OK for small/medium synthetic sets)
    for td, th in train_fp:
        for vd, vh in val_fp:
            if hamming(th, vh) <= hamming_threshold and td.text != vd.text:
                pairs.append((td.id, vd.id, td.source, vd.source))
    return pairs


def for_small_corpus(n_docs: int) -> SplitConfig:
    if n_docs < 5000:
        return SplitConfig(train=0.98, validation=0.01, test=0.01)
    return SplitConfig()
