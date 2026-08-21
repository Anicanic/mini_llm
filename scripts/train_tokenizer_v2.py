#!/usr/bin/env python3
"""Train tokenizer v2 candidates (does not overwrite phase1 tokenizer)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.tokenizer import SPECIAL_TOKENS, MiniTokenizer, train_bpe_tokenizer  # noqa: E402
from mini_llm.streaming_dataset import tokenizer_file_hash  # noqa: E402


def collect_texts(globs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for g in globs:
        if g.is_file():
            files.append(g)
        else:
            files.extend(sorted(Path(".").glob(str(g))))
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="JSONL files")
    ap.add_argument("--output-root", type=Path, default=Path("artifacts/tokenizer_v2"))
    ap.add_argument("--vocab-sizes", nargs="+", type=int, default=[16384, 24000, 32000])
    args = ap.parse_args()

    # Merge inputs into a temp jsonl for trainer
    merged = args.output_root / "_merged_train.jsonl"
    merged.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with merged.open("w", encoding="utf-8") as out:
        for path in args.inputs:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text")
                    if not text:
                        continue
                    out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"merged {n} docs -> {merged}")

    results = []
    for vs in args.vocab_sizes:
        out_dir = args.output_root / f"vocab_{vs}"
        t0 = time.perf_counter()
        tok = train_bpe_tokenizer(merged, out_dir, vocab_size=vs, min_frequency=2)
        dt = time.perf_counter() - t0
        thash = tokenizer_file_hash(out_dir / "tokenizer.json")
        # Record special token ids
        special_ids = {
            t: tok.tokenizer.token_to_id(t) for t in SPECIAL_TOKENS
        }
        meta = {
            "requested_vocab_size": vs,
            "actual_vocab_size": tok.vocab_size,
            "train_seconds": dt,
            "tokenizer_hash": thash,
            "special_token_ids": special_ids,
        }
        (out_dir / "tokenizer_v2_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        results.append(meta)
        print(meta)

    (args.output_root / "candidates_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
