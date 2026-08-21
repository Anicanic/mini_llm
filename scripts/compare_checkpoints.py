#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("reports/checkpoint_compare.md"))
    args = ap.parse_args()

    rows = []
    for d in args.eval_dirs:
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rows.append(m)
    rows.sort(key=lambda r: r.get("checkpoint_step") or 0)

    lines = [
        "# Checkpoint comparison",
        "",
        "| step | val loss | val ppl | kv_equal | gens |",
        "|-----:|---------:|--------:|:--------:|-----:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('checkpoint_step')} | {r.get('validation_loss'):.6f} | "
            f"{r.get('validation_perplexity'):.4f} | {r.get('kv_cache_tokens_equal')} | "
            f"{len(r.get('generations') or [])} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
