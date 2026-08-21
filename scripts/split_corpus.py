#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import read_jsonl, write_jsonl, write_stats  # noqa: E402
from mini_llm.data_split import for_small_corpus, split_documents  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    docs = list(read_jsonl(args.input))
    cfg = for_small_corpus(len(docs))
    res = split_documents(docs, cfg)
    for name, arr in ("train", res.train), ("validation", res.validation), ("test", res.test):
        write_jsonl(arr, args.output_dir / f"{name}.jsonl")
    write_stats(
        args.output_dir / "split_stats.json",
        {
            "train": len(res.train),
            "validation": len(res.validation),
            "test": len(res.test),
            "contamination_pairs": len(res.contamination_pairs),
        },
    )
    print("split", len(res.train), len(res.validation), len(res.test))


if __name__ == "__main__":
    main()
