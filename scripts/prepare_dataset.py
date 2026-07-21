#!/usr/bin/env python3
"""Pack JSONL into binary next-token training blocks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.dataset import pack_jsonl_to_bin  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=512)
    args = parser.parse_args()

    stats = pack_jsonl_to_bin(
        args.input,
        args.tokenizer,
        args.output_dir,
        sequence_length=args.sequence_length,
    )
    print(
        f"Packed documents={stats.documents} tokens={stats.total_tokens} "
        f"blocks={stats.num_blocks} skipped={stats.skipped_samples} -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
