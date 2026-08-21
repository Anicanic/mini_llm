#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.mixture import MixtureSampler, load_mixture_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_mixture_config(args.config)
    sampler = MixtureSampler(cfg)
    it = iter(sampler)
    for _ in range(args.samples):
        next(it)
    report = {
        "ratios": sampler.ratio_report(),
        "sampled_tokens": sampler.stats.sampled_tokens,
        "epoch_equivalents": sampler.stats.epoch_equivalents,
        "warnings": sampler.stats.warnings,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
