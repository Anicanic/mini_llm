#!/usr/bin/env python3
"""Inspect corpus statistics without modifying inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import read_jsonl  # noqa: E402
from mini_llm.quality_filter import FilterConfig, evaluate_document  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--category", type=str, default="general")
    ap.add_argument("--sample", type=int, default=5)
    ap.add_argument("--dry-run-filter", action="store_true")
    args = ap.parse_args()

    docs = list(read_jsonl(args.input)) if args.input.suffix == ".jsonl" else []
    if args.input.is_dir():
        for f in sorted(args.input.rglob("*.jsonl")):
            docs.extend(read_jsonl(f))

    chars = sum(len(d.text) for d in docs)
    reasons: dict[str, int] = {}
    accepted = 0
    samples_ok, samples_bad = [], []
    for d in docs:
        r = evaluate_document(d.text, category=args.category or d.category)
        if r.accepted:
            accepted += 1
            if len(samples_ok) < args.sample:
                samples_ok.append(d.text[:120])
        else:
            for reason in r.reasons:
                reasons[reason] = reasons.get(reason, 0) + 1
            if len(samples_bad) < args.sample:
                samples_bad.append({"reasons": r.reasons, "snippet": d.text[:80]})

    out = {
        "documents": len(docs),
        "chars": chars,
        "est_tokens": int(chars / 3.5),
        "filter_accepted": accepted if args.dry_run_filter or True else None,
        "filter_reasons": reasons,
        "sample_accepted": samples_ok,
        "sample_rejected": samples_bad,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
