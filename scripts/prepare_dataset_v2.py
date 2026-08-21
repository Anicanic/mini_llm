#!/usr/bin/env python3
"""Pack processed JSONL into sharded packed dataset v2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import CorpusManifest, manifest_hash, read_jsonl  # noqa: E402
from mini_llm.streaming_dataset import (  # noqa: E402
    PackV2Config,
    pack_documents_to_shards,
    tokenizer_file_hash,
)
from mini_llm.tokenizer import MiniTokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="JSONL file or directory")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sequence-length", type=int, default=512)
    ap.add_argument("--target-tokens-per-shard", type=int, default=200_000)
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    tok = MiniTokenizer.from_file(args.tokenizer)
    thash = tokenizer_file_hash(
        args.tokenizer if args.tokenizer.is_file() else args.tokenizer / "tokenizer.json"
    )
    mhash = "none"
    if args.manifest and args.manifest.exists():
        mhash = manifest_hash(CorpusManifest.load(args.manifest))

    docs = []
    if args.input.is_file():
        docs = list(read_jsonl(args.input))
    else:
        for f in sorted(args.input.rglob("*.jsonl")):
            docs.extend(read_jsonl(f))

    meta = pack_documents_to_shards(
        docs,
        tok,
        args.output_dir,
        PackV2Config(
            sequence_length=args.sequence_length,
            target_tokens_per_shard=args.target_tokens_per_shard,
        ),
        tokenizer_hash=thash,
        manifest_hash=mhash,
    )
    print(
        f"packed docs={meta['documents']} tokens={meta['total_tokens']} "
        f"blocks={meta['num_blocks']} shards={len(meta['shards'])} -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
