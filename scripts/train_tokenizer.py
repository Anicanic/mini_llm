#!/usr/bin/env python3
"""Train a BPE tokenizer on JSONL {"text": ...} data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.tokenizer import train_bpe_tokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    tok = train_bpe_tokenizer(
        args.input,
        args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    print(f"Trained tokenizer vocab_size={tok.vocab_size} -> {args.output_dir}")


if __name__ == "__main__":
    main()
