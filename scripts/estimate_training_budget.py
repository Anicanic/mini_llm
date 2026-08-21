#!/usr/bin/env python3
"""Estimate training budget / storage / feasibility (not wall-clock guarantees)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.config import estimate_num_parameters, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--tokens-per-sec", type=float, default=20000.0, help="from smoke/benchmark")
    ap.add_argument("--output", type=Path, default=Path("reports/training_budget.md"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    params = estimate_num_parameters(cfg.model)
    tcfg = cfg.training
    if args.tokens is not None:
        tcfg.target_train_tokens = args.tokens
    tokens = tcfg.target_train_tokens or (
        tcfg.max_steps * tcfg.tokens_per_optimizer_step()
    )
    tcfg.target_train_tokens = tokens
    max_steps = tcfg.resolve_max_steps()
    tps_step = tcfg.tokens_per_optimizer_step()

    # Rough FLOPs ~ 6 * N * tokens (Kaplan-style)
    flops = 6.0 * params * tokens
    hours = tokens / max(args.tokens_per_sec, 1.0) / 3600.0

    # Memory rough: params fp32 + Adam (2 states) + grads + activations fudge
    bytes_params = params * 2  # bf16
    bytes_adam = params * 4 * 2  # fp32 moments
    bytes_grad = params * 2
    model_opt_gb = (bytes_params + bytes_adam + bytes_grad) / (1024**3)
    ckpt_gb = (params * 2 + bytes_adam) / (1024**3)
    packed_gb = tokens * 4 / (1024**3)  # uint32 tokens stream upper

    single_ok = model_opt_gb < 70  # H20 95GB with margin for activations
    ddp_useful = tokens >= 5e7
    fsdp_needed = params >= 1e9

    md = f"""# Training budget estimate

Config: `{args.config}`

| Item | Value |
|------|------:|
| Parameters | {params:,} ({params/1e6:.2f}M) |
| Sequence length | {tcfg.sequence_length} |
| Tokens / optimizer step | {tps_step:,} |
| Planned tokens | {tokens:,} |
| Optimizer steps | {max_steps:,} |
| Rough FLOPs (6NT) | {flops:.3e} |
| Est. hours @ {args.tokens_per_sec:.0f} tok/s | {hours:.2f} |
| Model+Adam (rough GiB) | {model_opt_gb:.2f} |
| Checkpoint (rough GiB) | {ckpt_gb:.2f} |
| Packed tokens (rough GiB) | {packed_gb:.2f} |
| Single-GPU feasible? | {single_ok} |
| DDP meaningful? | {ddp_useful} |
| FSDP necessary? | {fsdp_needed} |

Notes: estimates only; activation memory and fragmentation not fully modeled.
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
