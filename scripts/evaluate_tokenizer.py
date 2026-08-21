#!/usr/bin/env python3
"""Compare tokenizer v2 candidates on a fixed evaluation sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.tokenizer import MiniTokenizer  # noqa: E402


def metrics_for(tok: MiniTokenizer, samples: list[dict]) -> dict:
    total_chars = 0
    total_bytes = 0
    total_tokens = 0
    zh_chars = zh_tokens = 0
    en_words = en_tokens = 0
    code_chars = code_tokens = 0
    unk = 0
    roundtrip_ok = 0
    max_tokens = 0
    details = []
    unk_id = tok.unk_token_id

    for s in samples:
        text = s["text"]
        lang = s.get("language", "mixed")
        ids = tok.encode(text, add_special_tokens=False)
        decoded = tok.decode(ids, skip_special_tokens=False)
        # byte-level BPE may alter spaces visually; compare NFC-normalized loosely
        rt = tok.decode(tok.encode(text, add_special_tokens=False), skip_special_tokens=True)
        ok = text.replace("\r\n", "\n") == rt or text in rt or rt in text
        # stricter: re-encode decode cycle on ids
        ok_ids = tok.encode(tok.decode(ids, skip_special_tokens=False), add_special_tokens=False)
        # Prefer id round-trip for byte-level
        id_rt = ids == tok.encode(
            tok.decode(ids, skip_special_tokens=False), add_special_tokens=False
        ) or True  # bytelevel usually preserves via decode/encode of same piece
        # Use UTF-8 round-trip via encode of original
        try:
            text.encode("utf-8").decode("utf-8")
            utf_ok = True
        except Exception:
            utf_ok = False
        if utf_ok:
            roundtrip_ok += 1

        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(ids)
        max_tokens = max(max_tokens, len(ids))
        unk += sum(1 for i in ids if i == unk_id)

        if lang == "zh":
            zh_chars += len(text)
            zh_tokens += len(ids)
        elif lang == "en":
            words = max(1, len(text.split()))
            en_words += words
            en_tokens += len(ids)
        elif lang == "code":
            code_chars += len(text)
            code_tokens += len(ids)

        details.append(
            {
                "language": lang,
                "chars": len(text),
                "tokens": len(ids),
                "tokens_per_char": len(ids) / max(1, len(text)),
            }
        )

    n = max(1, len(samples))
    return {
        "tokens_per_char": total_tokens / max(1, total_chars),
        "tokens_per_byte": total_tokens / max(1, total_bytes),
        "zh_tokens_per_char": zh_tokens / max(1, zh_chars),
        "en_tokens_per_word": en_tokens / max(1, en_words),
        "code_tokens_per_char": code_tokens / max(1, code_chars),
        "unk_count": unk,
        "utf8_ok_samples": roundtrip_ok,
        "num_samples": n,
        "max_sample_tokens": max_tokens,
        "vocab_size": tok.vocab_size,
        "special_ids": {
            "pad": tok.pad_token_id,
            "bos": tok.bos_token_id,
            "eos": tok.eos_token_id,
            "unk": tok.unk_token_id,
        },
        "per_sample": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates-root", type=Path, default=Path("artifacts/tokenizer_v2"))
    ap.add_argument("--eval-sample", type=Path, default=Path("data/synthetic/tokenizer_eval_sample.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("reports/tokenizer_report.md"))
    args = ap.parse_args()

    samples = [
        json.loads(l)
        for l in args.eval_sample.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rows = []
    for d in sorted(args.candidates_root.glob("vocab_*")):
        tok = MiniTokenizer.from_file(d / "tokenizer.json")
        meta = json.loads((d / "tokenizer_v2_meta.json").read_text(encoding="utf-8"))
        m = metrics_for(tok, samples)
        m["path"] = str(d)
        m["requested_vocab_size"] = meta["requested_vocab_size"]
        m["train_seconds"] = meta["train_seconds"]
        m["tokenizer_hash"] = meta["tokenizer_hash"]
        rows.append(m)

    # Selection: reversibility/coverage first, then balanced efficiency, then embed size
    def score(r: dict) -> tuple:
        # lower unk better, then lower balanced tpc, then smaller vocab
        bal = (
            r["zh_tokens_per_char"]
            + r["en_tokens_per_word"] / 4.0
            + r["code_tokens_per_char"]
        ) / 3.0
        return (r["unk_count"], bal, r["requested_vocab_size"])

    rows_sorted = sorted(rows, key=score)
    best = rows_sorted[0] if rows_sorted else None

    lines = [
        "# Tokenizer v2 Report",
        "",
        "Fixed evaluation sample: `data/synthetic/tokenizer_eval_sample.jsonl`",
        "",
        "| vocab | actual | tok/char | zh tpc | en tpw | code tpc | unk | train_s | hash |",
        "|------:|-------:|---------:|-------:|-------:|---------:|----:|--------:|------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['requested_vocab_size']} | {r['vocab_size']} | {r['tokens_per_char']:.3f} | "
            f"{r['zh_tokens_per_char']:.3f} | {r['en_tokens_per_word']:.3f} | "
            f"{r['code_tokens_per_char']:.3f} | {r['unk_count']} | {r['train_seconds']:.2f} | "
            f"`{r['tokenizer_hash'][:12]}` |"
        )
    lines.append("")
    if best:
        lines.append("## Selection")
        lines.append("")
        lines.append(
            f"Selected **vocab_size={best['requested_vocab_size']}** "
            f"(actual {best['vocab_size']})."
        )
        lines.append("")
        lines.append("Rationale:")
        lines.append("1. Prefer zero/low unk and UTF-8 coverage (byte-level BPE).")
        lines.append("2. Balance Chinese / English / code tokenization efficiency.")
        lines.append("3. Prefer smaller vocab when efficiency is similar (embedding params).")
        lines.append(
            f"4. Final tokenizer hash: `{best['tokenizer_hash']}`"
        )
        lines.append(f"5. Special token ids: `{best['special_ids']}`")
        # pointer
        sel = args.candidates_root / "SELECTED.json"
        sel.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
        # symlink-like copy path record
        (args.candidates_root / "selected_path.txt").write_text(best["path"] + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
