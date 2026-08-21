# Phase-2 Training Report (120M smoke)

## What ran

| Item | Value |
|------|------|
| Config | `configs/train_120m_smoke.yaml` |
| Model params | **105,241,344** (vocab actual 1840) |
| Precision | bf16 |
| Sequence length | **448** (see caveat) |
| Micro batch / accum | 1 / 8 |
| Steps | 100 (+ resume to 110) |
| GPU | H20 (CUDA_VISIBLE_DEVICES=1) |
| Peak memory | ~2.16 GiB |
| Tokens/s (avg) | ~15.5k |
| Consumed tokens (100 steps) | **358,400** |
| Consumed tokens (to 110) | **394,240** |

## Losses

| Step | Train loss | Val loss | Val ppl |
|-----:|-----------:|---------:|--------:|
| ~0 (initial) | 7.70 | — | — |
| 25 | 1.34 | 2.47 | 11.84 |
| 50 | 0.94 | 1.73 | 5.65 |
| 75 | 0.61 | 1.28 | 3.58 |
| 100 | 0.86 | 1.14 | 3.13 |
| 110 (resume) | 0.39 | 1.11 (eval script) | 3.04 |

## Checkpoint / KV

- Saved: `checkpoints/120m_smoke/step_000050`, `step_000100`, `step_000110`
- Resume 100→110: OK (step/LR continuous)
- Eval KV cache: `tokens_equal=True` (`reports/eval/step_000110`)

## Caveats (critical)

1. Data is **synthetic**, not real pretraining corpus.
2. Smoke loss drop shows pipeline overfitting tiny packed shards — **not** language-model quality.
3. Platform bug: **120M + bf16 + seq≥480 SIGFPE** on this H20 / torch 2.3.1 stack; smoke forced `sequence_length=448`.
4. GPU0 was left nearly full by prior crash cores; smoke used GPU1.
5. Tokenizer actual vocab **1840** (corpus too small for 16k/24k/32k targets).

## Pilot

**Not started** — blocked on real corpus / token budget (see readiness report).
