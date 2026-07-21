#!/usr/bin/env python3
"""Train mini_llm from a YAML config (debug 30M only in this stage)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.config import load_config  # noqa: E402
from mini_llm.trainer import Trainer  # noqa: E402

BLOCKED = {"medium_300m.yaml", "target_1p3b.yaml"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.config.name in BLOCKED:
        raise SystemExit(
            f"Refusing to train {args.config.name} in this stage. "
            "Only debug_30m (or small_120m for local experiments) is allowed."
        )

    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps
    if args.resume is not None:
        cfg.training.resume = args.resume

    trainer = Trainer(cfg, project_root=args.project_root)
    trainer.maybe_resume(args.resume)
    summary = trainer.train()
    print(
        f"Done step={summary.final_step} loss={summary.final_loss:.6f} "
        f"initial_loss={summary.initial_loss:.6f} peak_mem_gb={summary.peak_memory_gb:.3f} "
        f"avg_tokens/s={summary.avg_tokens_per_sec:.1f}"
    )


if __name__ == "__main__":
    main()
