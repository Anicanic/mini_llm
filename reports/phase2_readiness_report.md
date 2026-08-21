# Phase-2 Readiness Report

**Final status: `BLOCKED_REAL_CORPUS`**

## 1. Phase-1 baseline

| Check | Result |
|-------|--------|
| Git tag `phase1-mini-llm-validated` | Yes (`d4331b1`) |
| Phase-1 pytest snapshot | 20 passed (`reports/baselines/phase1_pytest.txt`) |
| Phase-1 param counts | preserved in `reports/baselines/phase1_param_counts.txt` |
| Debug 30M checkpoints | preserved under `checkpoints/debug_30m/` |
| Current full pytest | **43 passed** (`reports/phase2_pytest.txt`) |

## 2. Added / modified files (high level)

- New modules: `data_manifest`, `normalization`, `quality_filter`, `deduplication`, `data_split`, `mixture`, `streaming_dataset`, `metrics`, `evaluation`
- New scripts: inspect/normalize/pipeline/tokenizer_v2/prepare_v2/benchmark/probe/evaluate/compare/budget/synthetic corpus, etc.
- New configs: `configs/data/*`, `train_120m_smoke.yaml`, `train_120m_pilot.yaml`
- New eval prompts: `eval/`
- Reports under `reports/`
- Trainer/config/train.py extended for packed v2, metrics JSONL, val ppl, pilot gate

## 3–9. Data / dedup / split

See `reports/corpus_report.md`.

- Real licensed corpora: **none provided**
- Synthetic docs processed: 2400 → 2111 after dedup
- Train/val/test: 2071 / 13 / 27
- Contamination pairs: **0**
- Packed smoke tokens: **~36.6k** (≪ 100M)

## 10–12. Tokenizer

See `reports/tokenizer_report.md`.

- Candidates requested: 16k / 24k / 32k
- Actual vocab (all): **1840**
- Selected target request: **16384**
- Hash: `5c5a4b6de6c00f8cbb8e271e2468210c66fe9e716fe136843f09d484857a414f`
- Special ids stable: pad=0, bos=1, eos=2, unk=3

## 13. 120M parameter count

With smoke vocab 1840: **105,241,344** parameters.

(With future vocab 16384 on same backbone, embedding table grows; re-count after real tokenizer.)

## 14. Dataloader benchmark

On tiny packed shards, `num_workers=0` was fastest (`reports/dataloader_benchmark.json`).
Default smoke config uses `num_workers=0`. Re-benchmark on real shards before pilot.

## 15. Batch-size probe

Automated probe hit platform issues (GPU0 filled by prior SIGFPE cores).
Manual/smoke setting: micro_batch=1, accum=8, seq=448, peak ~2.2 GiB on H20.

## 16–18. 120M smoke

See `reports/phase2_training_report.md`.

- Train loss 7.70 → 0.86 (100 steps) / 0.39 (110)
- Val loss/ppl @110: **1.11 / 3.04**
- Resume OK; KV equal True
- Generations: `reports/eval/step_000110/generations.jsonl`

## 19–20. Budget

See `reports/training_budget.md`. 100M-token pilot theoretically ~1.8h @15.5k tok/s on one H20 **if data and seq/bf16 issues are resolved**.

## 21. Commands executed (representative)

```bash
git tag phase1-mini-llm-validated
python scripts/make_synthetic_phase2_corpus.py
python scripts/normalize_corpus.py ...
python scripts/run_data_pipeline.py
python scripts/train_tokenizer_v2.py --vocab-sizes 16384 24000 32000 ...
python scripts/evaluate_tokenizer.py
python scripts/prepare_dataset_v2.py ...
python scripts/benchmark_dataloader.py ...
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --config configs/train_120m_smoke.yaml
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --config configs/train_120m_smoke.yaml \
  --resume checkpoints/120m_smoke/latest --max-steps 110
CUDA_VISIBLE_DEVICES=1 python scripts/evaluate_checkpoint.py ...
python scripts/estimate_training_budget.py --config configs/train_120m_pilot.yaml --tokens 100000000
pytest -q
```

## 22. Pytest

**43 passed**, 0 failed.

## 23. Open issues

1. No real corpus / licenses → pilot blocked.
2. Tokenizer cannot reach true 16k+ on synthetic data.
3. **120M bf16 SIGFPE for seq≥480** on current H20 + torch 2.3.1 (needs kernel/workaround before pilot@1024).
4. TensorBoard/system TF import noise (training still works).
5. Near-dedup is O(n²) SimHash — fine for medium data, replace for web-scale.

## 24. 100M-token pilot checklist

| Gate | Met? |
|------|------|
| Licenses registered for real data | **No** |
| ≥100M filtered train tokens | **No** (~37k packed) |
| ≥1M validation tokens | **No** |
| Train/val dedup contamination check | Yes (on synthetic) |
| Tokenizer report + fixed hash | Yes (synthetic-limited) |
| Manifest hash fixed | Yes |
| Dataloader not bottleneck | Needs re-check on real data |
| 120M smoke OK | **Yes** |
| Checkpoint resume OK | **Yes** |
| Disk for data + 2 ckpts | Yes (volume has space) |
| GPU memory margin | Yes for seq448; **seq1024 bf16 unresolved** |
| Non-slow pytest | **Yes (43)** |

## 25. DDP / FSDP readiness

- DDP short tests: **not run** (not required to pass pilot gate; multi-GPU present).
- FSDP: **not needed** for ~105–120M; required later for 1.3B.
- Entering multi-GPU/1.3B stage: **No** until real data + bf16/seq stability fixed.

## User must provide

- Data paths (JSONL / JSONL.GZ / TXT / directory / optional Parquet)
- Provenance + **license** + redistributable flag per source
- Expected size and ZH/EN/code mix
- Confirmation not to scrape / auto-download multi-GB dumps

## Status token

```text
BLOCKED_REAL_CORPUS
```
