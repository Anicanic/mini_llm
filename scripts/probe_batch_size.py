#!/usr/bin/env python3
"""Probe max micro-batch size with real forward+backward+optimizer step."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.config import load_config  # noqa: E402
from mini_llm.model import MiniLlamaForCausalLM  # noqa: E402
from mini_llm.optimizer import build_optimizer  # noqa: E402
from mini_llm.trainer import resolve_precision, select_device, set_seed  # noqa: E402


def try_batch(cfg, batch: int, seq: int, device, precision, dtype) -> tuple[bool, dict]:
    model = MiniLlamaForCausalLM(cfg.model).to(device)
    opt = build_optimizer(model, cfg.training)
    x = torch.randint(0, cfg.model.vocab_size, (batch, seq), device=device)
    y = torch.randint(0, cfg.model.vocab_size, (batch, seq), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    try:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision == "bf16"):
            loss = model(x, labels=y).loss
            assert loss is not None
        loss.backward()
        opt.step()
        if device.type == "cuda":
            stats = {
                "ok": True,
                "batch": batch,
                "allocated_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
                "reserved_gb": torch.cuda.max_memory_reserved(device) / 1024**3,
            }
        else:
            stats = {"ok": True, "batch": batch, "allocated_gb": 0.0, "reserved_gb": 0.0}
        return True, stats
    except torch.cuda.OutOfMemoryError:
        return False, {"ok": False, "batch": batch, "error": "OOM"}
    finally:
        del model, opt, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--memory-margin", type=float, default=0.15)
    ap.add_argument("--output", type=Path, default=Path("reports/batch_probe.json"))
    args = ap.parse_args()

    set_seed(0)
    cfg = load_config(args.config)
    device = select_device(True)
    precision, dtype = resolve_precision(cfg.training.precision, device)
    seq = cfg.training.sequence_length

    results = []
    best = 0
    best_stats = {}
    for b in range(1, args.max_batch + 1):
        ok, stats = try_batch(cfg, b, seq, device, precision, dtype)
        results.append(stats)
        print(stats)
        if not ok:
            break
        # margin check against total mem
        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory / 1024**3
            if stats["reserved_gb"] > total * (1.0 - args.memory_margin):
                print("stop: exceeds memory margin")
                break
        best = b
        best_stats = stats

    out = {
        "best_micro_batch_size": best,
        "best": best_stats,
        "trials": results,
        "precision": precision,
        "sequence_length": seq,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("best_micro_batch_size", best)


if __name__ == "__main__":
    main()
