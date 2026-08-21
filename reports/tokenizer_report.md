# Tokenizer v2 Report

Fixed evaluation sample: `data/synthetic/tokenizer_eval_sample.jsonl`

| vocab | actual | tok/char | zh tpc | en tpw | code tpc | unk | train_s | hash |
|------:|-------:|---------:|-------:|-------:|---------:|----:|--------:|------|
| 16384 | 1840 | 0.739 | 1.239 | 4.375 | 0.484 | 10 | 0.32 | `5c5a4b6de6c0` |
| 24000 | 1840 | 0.739 | 1.239 | 4.375 | 0.484 | 10 | 0.30 | `5c5a4b6de6c0` |
| 32000 | 1840 | 0.739 | 1.239 | 4.375 | 0.484 | 10 | 0.26 | `5c5a4b6de6c0` |

## Selection

Selected **vocab_size=16384** (actual 1840).

Rationale:
1. Prefer zero/low unk and UTF-8 coverage (byte-level BPE).
2. Balance Chinese / English / code tokenization efficiency.
3. Prefer smaller vocab when efficiency is similar (embedding params).
4. Final tokenizer hash: `5c5a4b6de6c00f8cbb8e271e2468210c66fe9e716fe136843f09d484857a414f`
5. Special token ids: `{'pad': 0, 'bos': 1, 'eos': 2, 'unk': 3}`

## Important limitation

All three candidates collapsed to the **same actual vocab (1840)** because the synthetic training corpus is tiny.
The selected **target request size is 16384** for future real-data runs; smoke training used `model.vocab_size=1840` matching the trained tokenizer file.

Phase-1 debug tokenizer under `data/debug/tokenizer/` was **not** modified.

