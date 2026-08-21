#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.evaluation import evaluate_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--prompt-dir", type=Path, default=Path("eval"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-batches", type=int, default=20)
    args = ap.parse_args()
    result = evaluate_checkpoint(
        args.checkpoint.resolve(),
        args.eval_data,
        args.prompt_dir,
        args.output,
        max_batches=args.max_batches,
    )
    print(
        f"step={result.checkpoint_step} val_loss={result.validation_loss:.6f} "
        f"ppl={result.validation_perplexity:.4f} kv_equal={result.kv_cache_tokens_equal}"
    )


if __name__ == "__main__":
    main()
