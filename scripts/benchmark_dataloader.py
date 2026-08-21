#!/usr/bin/env python3
"""Benchmark packed dataloader throughput for different num_workers."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.streaming_dataset import PackedShardDataset  # noqa: E402


def bench(data_dir: Path, batch_size: int, num_workers: int, steps: int, pin_memory: bool) -> dict:
    ds = PackedShardDataset(data_dir)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    it = iter(loader)
    # warmup
    for _ in range(min(3, steps)):
        try:
            next(it)
        except StopIteration:
            it = iter(loader)
            next(it)
    t0 = time.perf_counter()
    tokens = 0
    samples = 0
    wait = 0.0
    for _ in range(steps):
        w0 = time.perf_counter()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        wait += time.perf_counter() - w0
        samples += x.size(0)
        tokens += x.numel()
    dt = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux ru_maxrss is KB
    return {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "steps": steps,
        "samples_per_s": samples / dt,
        "tokens_per_s": tokens / dt,
        "avg_batch_wait_s": wait / steps,
        "wall_s": dt,
        "rss_mb": rss / 1024.0,
        "dataloader_wait_fraction": wait / dt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4, 8])
    ap.add_argument("--output", type=Path, default=Path("reports/dataloader_benchmark.json"))
    args = ap.parse_args()

    results = []
    for w in args.workers:
        pin = w > 0 and torch.cuda.is_available()
        try:
            results.append(bench(args.data_dir, args.batch_size, w, args.steps, pin))
            print(results[-1])
        except Exception as e:
            results.append({"num_workers": w, "error": str(e)})
            print("error", w, e)

    # Prefer best tokens/s with wait_fraction < 0.5
    valid = [r for r in results if "tokens_per_s" in r]
    recommended = None
    if valid:
        candidates = [r for r in valid if r["dataloader_wait_fraction"] < 0.5] or valid
        recommended = max(candidates, key=lambda r: r["tokens_per_s"])

    out = {"results": results, "recommended": recommended}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("recommended", recommended)


if __name__ == "__main__":
    main()
