"""Reproducible token-weighted mixture sampler over JSONL sources."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

from mini_llm.data_manifest import InternalDocument, read_jsonl

LOGGER = logging.getLogger(__name__)


@dataclass
class MixtureSource:
    name: str
    path: str
    target_weight: float
    documents: list[InternalDocument] = field(default_factory=list)
    token_estimate: int = 0


@dataclass
class MixtureConfig:
    seed: int = 20260721
    sources: list[MixtureSource] = field(default_factory=list)
    oversample_warn_epochs: float = 5.0


@dataclass
class MixtureStats:
    sampled_tokens: dict[str, int] = field(default_factory=dict)
    sampled_docs: dict[str, int] = field(default_factory=dict)
    epoch_equivalents: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def load_mixture_config(path: Path) -> MixtureConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources = [
        MixtureSource(name=s["name"], path=s["path"], target_weight=float(s["target_weight"]))
        for s in raw["sources"]
    ]
    return MixtureConfig(seed=int(raw.get("seed", 20260721)), sources=sources)


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.5) + 1)


def load_source_documents(source: MixtureSource) -> MixtureSource:
    path = Path(source.path)
    docs: list[InternalDocument] = []
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
        for f in files:
            docs.extend(list(read_jsonl(f)))
    else:
        docs = list(read_jsonl(path))
    source.documents = docs
    source.token_estimate = sum(_estimate_tokens(d.text) for d in docs)
    return source


def prepare_mixture(cfg: MixtureConfig) -> MixtureConfig:
    for s in cfg.sources:
        load_source_documents(s)
    total_w = sum(s.target_weight for s in cfg.sources)
    if abs(total_w - 1.0) > 1e-3:
        raise ValueError(f"mixture weights must sum to ~1.0, got {total_w}")
    return cfg


class MixtureSampler:
    """Infinite iterator sampling documents by target token weights."""

    def __init__(self, cfg: MixtureConfig, worker_id: int = 0, num_workers: int = 1) -> None:
        self.cfg = prepare_mixture(cfg) if any(not s.documents for s in cfg.sources) else cfg
        self.worker_id = worker_id
        self.num_workers = max(1, num_workers)
        self.rng = np.random.default_rng(self.cfg.seed + worker_id * 1009)
        self.stats = MixtureStats(
            sampled_tokens={s.name: 0 for s in self.cfg.sources},
            sampled_docs={s.name: 0 for s in self.cfg.sources},
        )
        self._cursors = {s.name: worker_id % max(len(s.documents), 1) for s in self.cfg.sources}
        self._weights = np.array([s.target_weight for s in self.cfg.sources], dtype=np.float64)
        self._weights /= self._weights.sum()
        self._names = [s.name for s in self.cfg.sources]
        self._by_name = {s.name: s for s in self.cfg.sources}

    def state_dict(self) -> dict[str, Any]:
        return {
            "cursors": dict(self._cursors),
            "sampled_tokens": dict(self.stats.sampled_tokens),
            "sampled_docs": dict(self.stats.sampled_docs),
            "rng_state": self.rng.bit_generator.state,
            "worker_id": self.worker_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._cursors = dict(state["cursors"])
        self.stats.sampled_tokens = dict(state["sampled_tokens"])
        self.stats.sampled_docs = dict(state["sampled_docs"])
        self.rng.bit_generator.state = state["rng_state"]

    def _next_from(self, source: MixtureSource) -> InternalDocument:
        n = len(source.documents)
        if n == 0:
            raise RuntimeError(f"empty mixture source: {source.name}")
        idx = self._cursors[source.name]
        # stride by num_workers so workers don't clone streams
        doc = source.documents[idx % n]
        self._cursors[source.name] = (idx + self.num_workers) % n
        return doc

    def __iter__(self) -> Iterator[InternalDocument]:
        while True:
            name = self._names[int(self.rng.choice(len(self._names), p=self._weights))]
            source = self._by_name[name]
            doc = self._next_from(source)
            tok = _estimate_tokens(doc.text)
            self.stats.sampled_tokens[name] += tok
            self.stats.sampled_docs[name] += 1
            if source.token_estimate > 0:
                eq = self.stats.sampled_tokens[name] / source.token_estimate
                self.stats.epoch_equivalents[name] = eq
                if eq >= self.cfg.oversample_warn_epochs and name not in "".join(
                    self.stats.warnings
                ):
                    msg = (
                        f"source {name} oversampled to ~{eq:.1f} epoch-equivalents "
                        f"(tokens={self.stats.sampled_tokens[name]})"
                    )
                    LOGGER.warning(msg)
                    self.stats.warnings.append(msg)
            yield doc

    def ratio_report(self) -> dict[str, float]:
        total = sum(self.stats.sampled_tokens.values()) or 1
        return {k: v / total for k, v in self.stats.sampled_tokens.items()}
