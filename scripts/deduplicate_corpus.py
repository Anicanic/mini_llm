#!/usr/bin/env python3
"""CLI wrapper: exact + near dedup on internal JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import read_jsonl, write_jsonl, write_stats  # noqa: E402
from mini_llm.deduplication import DedupConfig, deduplicate_documents  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    docs = list(read_jsonl(args.input))
    kept, stats, groups = deduplicate_documents(docs, DedupConfig())
    write_jsonl(kept, args.output)
    write_stats(
        args.output.with_suffix(".dedup.json"),
        {"stats": asdict(stats), "groups": groups[:100]},
    )
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    main()
