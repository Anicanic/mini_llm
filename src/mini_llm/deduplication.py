"""Exact and approximate (SimHash) document deduplication."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from mini_llm.data_manifest import InternalDocument
from mini_llm.normalization import NormalizeConfig, normalize_text

_TOKEN_RE = re.compile(r"\w+|[\u4e00-\u9fff]", re.UNICODE)


@dataclass
class DedupConfig:
    simhash_bits: int = 64
    simhash_hamming_threshold: int = 3
    ngram_size: int = 3


@dataclass
class DedupStats:
    input_documents: int = 0
    exact_duplicates: int = 0
    exact_duplicate_bytes: int = 0
    near_duplicates: int = 0
    kept_documents: int = 0
    within_source_exact: dict[str, int] = field(default_factory=dict)
    cross_source_exact: int = 0
    groups: int = 0


def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def simhash(text: str, bits: int = 64, ngram: int = 3) -> int:
    tokens = _tokenize(text)
    if not tokens:
        return 0
    grams = (
        ["".join(tokens[i : i + ngram]) for i in range(max(1, len(tokens) - ngram + 1))]
        if len(tokens) >= ngram
        else tokens
    )
    v = [0] * bits
    for g in grams:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
        for i in range(bits):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i, x in enumerate(v):
        if x >= 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _quality_score(doc: InternalDocument) -> tuple:
    """Higher is better; deterministic keep rule."""
    meta = doc.metadata or {}
    license_clear = 1 if doc.license and doc.license.lower() not in {"unknown", "none", ""} else 0
    meta_len = len(meta)
    text_len = len(doc.text)
    # Prefer clearer license, richer metadata, longer text; break ties by id
    return (license_clear, meta_len, text_len, doc.id)


def deduplicate_documents(
    docs: Iterable[InternalDocument],
    cfg: DedupConfig | None = None,
    normalize: bool = True,
) -> tuple[list[InternalDocument], DedupStats, list[list[str]]]:
    """Exact then near-dedup. Returns kept docs, stats, duplicate groups (ids)."""
    cfg = cfg or DedupConfig()
    ncfg = NormalizeConfig()
    stats = DedupStats()
    by_hash: dict[str, list[InternalDocument]] = defaultdict(list)
    source_hashes: dict[str, set[str]] = defaultdict(set)

    materialized: list[InternalDocument] = []
    for doc in docs:
        stats.input_documents += 1
        text = normalize_text(doc.text, ncfg) if normalize else doc.text
        doc = InternalDocument(
            id=doc.id,
            text=text,
            source=doc.source,
            language=doc.language,
            category=doc.category,
            license=doc.license,
            metadata={**doc.metadata, "norm_hash": exact_hash(text)},
        )
        materialized.append(doc)
        h = doc.metadata["norm_hash"]
        by_hash[h].append(doc)

    # Exact dedup: keep best per hash
    exact_kept: list[InternalDocument] = []
    groups: list[list[str]] = []
    for h, group in by_hash.items():
        group_sorted = sorted(group, key=_quality_score, reverse=True)
        winner = group_sorted[0]
        exact_kept.append(winner)
        if len(group) > 1:
            stats.exact_duplicates += len(group) - 1
            stats.exact_duplicate_bytes += sum(len(d.text.encode("utf-8")) for d in group[1:])
            groups.append([d.id for d in group_sorted])
            sources = {d.source for d in group}
            if len(sources) > 1:
                stats.cross_source_exact += 1
            for d in group[1:]:
                stats.within_source_exact[d.source] = stats.within_source_exact.get(d.source, 0) + 1
        source_hashes[winner.source].add(h)

    # Near-dedup among exact-kept
    fingerprints: list[tuple[InternalDocument, int]] = [
        (d, simhash(d.text, bits=cfg.simhash_bits, ngram=cfg.ngram_size)) for d in exact_kept
    ]
    parent = list(range(len(fingerprints)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            # attach lower-quality root under higher-quality
            if _quality_score(fingerprints[ri][0]) >= _quality_score(fingerprints[rj][0]):
                parent[rj] = ri
            else:
                parent[ri] = rj

    for i in range(len(fingerprints)):
        for j in range(i + 1, len(fingerprints)):
            if hamming(fingerprints[i][1], fingerprints[j][1]) <= cfg.simhash_hamming_threshold:
                union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(fingerprints)):
        clusters[find(i)].append(i)

    kept: list[InternalDocument] = []
    for root, members in clusters.items():
        members_sorted = sorted(members, key=lambda i: _quality_score(fingerprints[i][0]), reverse=True)
        kept.append(fingerprints[members_sorted[0]][0])
        if len(members_sorted) > 1:
            stats.near_duplicates += len(members_sorted) - 1
            groups.append([fingerprints[i][0].id for i in members_sorted])

    stats.kept_documents = len(kept)
    stats.groups = len(groups)
    # Stable order by id for reproducibility of downstream splits
    kept.sort(key=lambda d: d.id)
    return kept, stats, groups
