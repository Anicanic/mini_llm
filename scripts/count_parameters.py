#!/usr/bin/env python3
"""Count parameters for model configs (1.3B uses meta device)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.config import estimate_num_parameters, load_config  # noqa: E402
from mini_llm.model import MiniLlamaForCausalLM  # noqa: E402

CONFIGS = [
    "configs/debug_30m.yaml",
    "configs/small_120m.yaml",
    "configs/medium_300m.yaml",
    "configs/target_1p3b.yaml",
]


def count_one(config_path: Path, use_meta: bool) -> tuple[int, int]:
    cfg = load_config(config_path)
    closed = estimate_num_parameters(cfg.model)
    if use_meta:
        with torch.device("meta"):
            model = MiniLlamaForCausalLM(cfg.model)
            # meta tensors: numel still valid
            n = sum(p.numel() for p in model.parameters())
    else:
        model = MiniLlamaForCausalLM(cfg.model)
        n = model.num_parameters(trainable_only=False)
        del model
    return n, closed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    paths: list[Path]
    if args.all or args.config is None:
        paths = [ROOT / p for p in CONFIGS]
    else:
        paths = [args.config if args.config.is_absolute() else ROOT / args.config]

    for path in paths:
        use_meta = "1p3b" in path.name or "medium_300m" in path.name
        # medium can instantiate on CPU; still allow meta for safety on huge configs
        if "1p3b" in path.name:
            use_meta = True
        n, closed = count_one(path, use_meta=use_meta or "1p3b" in path.name)
        print(
            f"{path.name}: params={n:,} ({n / 1e6:.2f}M) "
            f"closed_form={closed:,} meta={use_meta or '1p3b' in path.name}"
        )


if __name__ == "__main__":
    main()
