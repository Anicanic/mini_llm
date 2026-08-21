#!/usr/bin/env python3
"""Normalize raw corpora into internal JSONL schema (read-only inputs)."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import (  # noqa: E402
    InternalDocument,
    stable_document_id,
    write_jsonl,
    write_stats,
)
from mini_llm.normalization import NormalizeConfig, normalize_text  # noqa: E402


def iter_raw_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files: list[Path] = []
    for ext in ("*.jsonl", "*.jsonl.gz", "*.txt"):
        files.extend(sorted(path.rglob(ext)))
    return files


def load_records(path: Path, source: str, language: str, category: str, license_name: str):
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".jsonl.gz") else open
    mode = "rt"
    if path.suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        yield {
            "text": text,
            "source": source,
            "language": language,
            "category": category,
            "license": license_name,
            "path_hint": str(path),
        }
        return
    with opener(path, mode, encoding="utf-8", errors="replace") as f:  # type: ignore[arg-type]
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                yield {
                    "_error": "bad_json",
                    "path_hint": f"{path}:{line_no}",
                }
                continue
            if isinstance(obj, dict) and "text" in obj:
                yield {
                    "text": obj["text"],
                    "source": obj.get("source", source),
                    "language": obj.get("language", language),
                    "category": obj.get("category", category),
                    "license": obj.get("license", license_name),
                    "metadata": obj.get("metadata") or {},
                    "path_hint": f"{path}:{line_no}",
                }
            else:
                yield {"_error": "missing_text", "path_hint": f"{path}:{line_no}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source", type=str, required=True)
    ap.add_argument("--language", type=str, default="unknown")
    ap.add_argument("--category", type=str, default="general")
    ap.add_argument("--license", type=str, default="unknown")
    args = ap.parse_args()

    docs: list[InternalDocument] = []
    stats = {"documents": 0, "bad_json": 0, "missing_text": 0, "chars": 0}
    for fp in iter_raw_files(args.input):
        for rec in load_records(fp, args.source, args.language, args.category, args.license):
            if "_error" in rec:
                stats[rec["_error"]] = stats.get(rec["_error"], 0) + 1
                continue
            raw_text = rec["text"]
            if not isinstance(raw_text, str):
                stats["missing_text"] += 1
                continue
            # id from pre-normalization text
            doc_id = stable_document_id(raw_text, rec["source"], rec.get("path_hint", ""))
            text = normalize_text(raw_text, NormalizeConfig())
            docs.append(
                InternalDocument(
                    id=doc_id,
                    text=text,
                    source=rec["source"],
                    language=rec["language"],
                    category=rec["category"],
                    license=rec["license"],
                    metadata=rec.get("metadata") or {},
                )
            )
            stats["documents"] += 1
            stats["chars"] += len(text)

    n = write_jsonl(docs, args.output)
    write_stats(args.output.with_suffix(".stats.json"), stats)
    print(f"normalized {n} docs -> {args.output}")


if __name__ == "__main__":
    main()
