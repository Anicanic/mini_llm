#!/usr/bin/env python3
"""End-to-end Phase-2 data pipeline on normalized JSONL sources."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.data_manifest import (  # noqa: E402
    CorpusManifest,
    CorpusSource,
    InternalDocument,
    read_jsonl,
    write_jsonl,
    write_stats,
    manifest_hash,
)
from mini_llm.data_split import SplitConfig, for_small_corpus, split_documents  # noqa: E402
from mini_llm.deduplication import DedupConfig, deduplicate_documents  # noqa: E402
from mini_llm.quality_filter import (  # noqa: E402
    FilterConfig,
    evaluate_document,
    safe_rejection_log_entry,
)


SOURCES = [
    ("chinese_general", "zh", "general"),
    ("english_general", "en", "general"),
    ("code", "code", "code"),
    ("technical_documents", "mixed", "technical"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=Path("data/synthetic/raw"))
    ap.add_argument("--norm-root", type=Path, default=Path("data/synthetic/normalized"))
    ap.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # Expect normalize_corpus already run into norm-root/<source>/docs.jsonl
    all_docs: list[InternalDocument] = []
    filter_counts: dict[str, int] = {}
    privacy_totals: dict[str, int] = {}
    rejections: list[dict] = []

    for name, language, category in SOURCES:
        path = args.norm_root / name / "docs.jsonl"
        if not path.exists():
            print(f"skip missing {path}")
            continue
        for doc in read_jsonl(path):
            res = evaluate_document(
                doc.text, category=category, cfg=FilterConfig(min_chars=16)
            )
            for k, v in res.privacy_hits.items():
                privacy_totals[k] = privacy_totals.get(k, 0) + v
            if not res.accepted:
                for r in res.reasons:
                    filter_counts[r] = filter_counts.get(r, 0) + 1
                rejections.append(
                    safe_rejection_log_entry(doc.id, res.reasons, res.privacy_hits, doc.text)
                )
                continue
            text = res.redacted_text if res.redacted_text is not None else doc.text
            all_docs.append(
                InternalDocument(
                    id=doc.id,
                    text=text,
                    source=name,
                    language=language,
                    category=category,
                    license=doc.license,
                    metadata=doc.metadata,
                )
            )

    kept, dedup_stats, groups = deduplicate_documents(all_docs, DedupConfig())
    split_cfg = for_small_corpus(len(kept))
    split = split_documents(kept, split_cfg, duplicate_groups=groups)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "accepted": len(all_docs),
                    "after_dedup": len(kept),
                    "filter_counts": filter_counts,
                    "privacy": privacy_totals,
                    "splits": {
                        "train": len(split.train),
                        "validation": len(split.validation),
                        "test": len(split.test),
                    },
                    "contamination_pairs": len(split.contamination_pairs),
                },
                indent=2,
            )
        )
        return

    # Write per-source split files
    for split_name, docs in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        by_source: dict[str, list[InternalDocument]] = {}
        for d in docs:
            by_source.setdefault(d.source, []).append(d)
        for source, sdocs in by_source.items():
            out = args.processed_root / source / split_name / "docs.jsonl"
            write_jsonl(sdocs, out)

    rej_path = args.processed_root / "rejection_log.jsonl"
    rej_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rejections) + "\n",
        encoding="utf-8",
    )

    manifest = CorpusManifest(
        mixture_name="synthetic_zh_en_code",
        notes="Synthetic Phase-2 validation corpus; NOT real pretraining data.",
        sources=[
            CorpusSource(
                name=n,
                path=str(args.processed_root / n),
                language=lang,
                category=cat,
                license="synthetic-cc0",
                redistributable=True,
                format="jsonl",
                filtered_documents=sum(1 for d in kept if d.source == n),
            )
            for n, lang, cat in SOURCES
        ],
    )
    man_path = args.processed_root / "corpus_manifest.yaml"
    manifest.save(man_path)

    report = {
        "input_after_filter": len(all_docs),
        "filter_reject_counts": filter_counts,
        "privacy_totals": privacy_totals,
        "dedup": {
            "input": dedup_stats.input_documents,
            "exact_duplicates": dedup_stats.exact_duplicates,
            "near_duplicates": dedup_stats.near_duplicates,
            "kept": dedup_stats.kept_documents,
            "cross_source_exact": dedup_stats.cross_source_exact,
        },
        "split": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
            "ratios": {"train": split_cfg.train, "validation": split_cfg.validation, "test": split_cfg.test},
            "contamination_pairs": len(split.contamination_pairs),
            "contamination_examples": split.contamination_pairs[:20],
        },
        "manifest_hash": manifest_hash(manifest),
        "rejection_log": str(rej_path),
    }
    write_stats(args.processed_root / "pipeline_stats.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
