from __future__ import annotations

from pathlib import Path

from mini_llm.data_manifest import InternalDocument, write_jsonl
from mini_llm.mixture import MixtureConfig, MixtureSampler, MixtureSource


def test_mixture_ratios_within_tolerance(tmp_path: Path) -> None:
    for name, n in [("a", 50), ("b", 50)]:
        docs = [
            InternalDocument(
                id=f"{name}{i}",
                text=("word " * 20) + name,
                source=name,
                language="en",
                category="general",
                license="mit",
            )
            for i in range(n)
        ]
        write_jsonl(docs, tmp_path / name / "docs.jsonl")

    cfg = MixtureConfig(
        seed=123,
        sources=[
            MixtureSource("a", str(tmp_path / "a" / "docs.jsonl"), 0.7),
            MixtureSource("b", str(tmp_path / "b" / "docs.jsonl"), 0.3),
        ],
    )
    sampler = MixtureSampler(cfg)
    it = iter(sampler)
    for _ in range(2000):
        next(it)
    ratios = sampler.ratio_report()
    assert abs(ratios["a"] - 0.7) < 0.08
    assert abs(ratios["b"] - 0.3) < 0.08


def test_workers_different_streams(tmp_path: Path) -> None:
    docs = [
        InternalDocument(
            id=f"d{i}",
            text=f"document {i} " * 10,
            source="a",
            language="en",
            category="general",
            license="mit",
        )
        for i in range(40)
    ]
    write_jsonl(docs, tmp_path / "a.jsonl")
    cfg = MixtureConfig(
        seed=0,
        sources=[MixtureSource("a", str(tmp_path / "a.jsonl"), 1.0)],
    )
    s0 = MixtureSampler(cfg, worker_id=0, num_workers=2)
    s1 = MixtureSampler(cfg, worker_id=1, num_workers=2)
    ids0 = [next(iter(s0)).id for _ in range(20)]
    # reset iterators
    s0 = MixtureSampler(cfg, worker_id=0, num_workers=2)
    s1 = MixtureSampler(cfg, worker_id=1, num_workers=2)
    seq0 = [next(iter(s0)).id for _ in range(10)]
    # properly consume from dedicated iters
    it0, it1 = iter(MixtureSampler(cfg, 0, 2)), iter(MixtureSampler(cfg, 1, 2))
    seq0 = [next(it0).id for _ in range(15)]
    seq1 = [next(it1).id for _ in range(15)]
    assert seq0 != seq1
