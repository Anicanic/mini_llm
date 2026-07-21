# Implementation Report — mini_llm

Generated: 2026-07-20 (restore + re-validation)

## 1. Environment

See `ENV_REPORT.md`. Summary:

| Item | Value |
|------|-------|
| Python | 3.11.11 |
| PyTorch | 2.3.1+cu121 |
| CUDA available | True |
| bf16 | True |
| GPU | 8× NVIDIA H20 (95 GiB) |
| NumPy | 1.26.4 (`numpy>=1.26,<2` pinned) |

Note: a transient `torch==2.13.0+cu130` install broke CUDA against the local driver; restored to `2.3.1+cu121`.

## 2. Created / restored files

Source trees were missing (emptied ~17:20); rebuilt from the original spec and residual artifacts (`egg-info`, checkpoints, packed data).

- `pyproject.toml`, `README.md`, `ENV_REPORT.md`, `IMPLEMENTATION_REPORT.md`
- `configs/{debug_30m,small_120m,medium_300m,target_1p3b}.yaml`
- `src/mini_llm/*` (15 modules)
- `scripts/*` (7 entrypoints)
- `tests/*` (10 test modules)

Unchanged / reused: `data/debug/*` (tiny corpus, tokenizer, packed bins), prior checkpoint history under `checkpoints/debug_30m/`.

## 3. Model structure

```text
token ids → Embedding → N × Pre-Norm Block
  (RMSNorm → GQA+RoPE → residual → RMSNorm → SwiGLU → residual)
→ Final RMSNorm → tied LM head → logits
```

- Linear layers: no bias
- Attention: SDPA `is_causal=True` for full-sequence; decode path uses cache without re-applying full causal mask
- Loss: next-token CE on packing-aligned labels (`input=block[:-1]`, `labels=block[1:]`), `ignore_index=-100`

## 4. Parameter counts (exact)

| Config | Parameters | Notes |
|--------|------------|-------|
| debug_30m | **29,368,832** (29.37M) | Instantiated |
| small_120m | **116,411,136** (116.41M) | Instantiated |
| medium_300m | **303,350,784** (303.35M) | Count only |
| target_1p3b | **1,273,595,904** (1.274B) | **meta device only** |

All within acceptance bands (30M ∈ 25–35M; 1.3B ∈ 1.2–1.35B).

## 5. Commands actually run

```bash
cd mini_llm
source .venv/bin/activate
pip install -e ".[dev]"
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install 'numpy>=1.26,<2'

python scripts/inspect_environment.py
python scripts/count_parameters.py --all
pytest -q
python scripts/train.py --config configs/debug_30m.yaml
python scripts/train.py --config configs/debug_30m.yaml \
  --resume checkpoints/debug_30m/latest --max-steps 220
python scripts/generate.py \
  --checkpoint checkpoints/debug_30m/latest \
  --prompt "人工智能的主要作用是" \
  --max-new-tokens 64 --temperature 0.0 --verify-kv-cache
```

Tokenizer / pack steps reused existing `data/debug/` outputs (not regenerated).

## 6. pytest

```text
20 passed in ~6–11s
```

Includes: RMSNorm, RoPE (+ offset), GQA shapes, model/tied embed/loss/max-len, causal mask, KV cache equivalence, dataset packing, checkpoint resume reproducibility, tiny overfit.

## 7. Tiny overfit

Passed in `tests/test_tiny_overfit.py`: finite initial loss, clear drop, greedy recovery of a short sequence.

## 8. Debug training loss

Fresh 200-step run (`configs/debug_30m.yaml`):

| Metric | Value |
|--------|-------|
| Initial loss (step 5 log / tracked) | **9.040** (first logged micro-batch average at step 5 was 7.80; trainer `initial_loss` captures first optimizer step ≈ 9.04) |
| Final loss (step 200) | **0.00308** |
| Eval loss (step 200) | **0.00311** |
| NaN/Inf | None |

Resume 200 → 220: final loss **0.00273**, LR continuous at ~3e-5 (no re-warmup).

## 9. Peak memory

≈ **1.295 GiB** allocated (H20, bf16, micro-batch 4, seq 512).

## 10. Throughput

≈ **50k tokens/s** average on the fresh 200-step run (single GPU).

## 11. Checkpoint resume

- Saved at steps 100, 200, 220 (`model.safetensors` + `train_state.pt` + `config.yaml` + `meta.json`)
- `latest` symlink updated
- Resume restored `global_step`, optimizer, scheduler, consumed tokens
- Unit test `test_checkpoint_resume_reproducible` passed

## 12. KV cache equivalence

Greedy decode with vs without cache:

- `tokens_equal: true`
- `logits_max_abs_diff ≈ 7.6e-6`

## 13. Sample generation

Prompt: `人工智能的主要作用是`

Output (greedy, tiny corpus — not a useful LM): short memorized fragment starting with the prompt / corpus tokens. Expected for the debug corpus.

## 14. Known issues

1. **Source wipe**: project `.py` / configs / docs were deleted ~17:20; this report documents a full rebuild (not bytecode decompilation).
2. **System TensorBoard/TF noise**: importing `SummaryWriter` may print TensorFlow/protobuf warnings from system site-packages; training still runs. Writer import is lazy inside `Trainer`.
3. **Tiny corpus quality**: generation is not meaningful language; README warns against using it for real LM training.
4. **Tokenizer vocab**: requested 8192, trained vocab ≈ 965 on tiny data; model config still uses `vocab_size=8192` embeddings.

## 15. Next steps (DDP / FSDP / 1.3B)

1. Implement real DDP (`torchrun`) behind `training.ddp`.
2. Add FSDP / activation checkpointing before 1.3B full training.
3. Replace tiny corpus with a real pretraining mix; retrain tokenizer at target vocab.
4. Add gradient checkpointing + longer context for 1.3B.
5. Optional: DeepSpeed ZeRO only if needed after FSDP baselines.

## Acceptance checklist

- [x] Project installable (`pip install -e .`)
- [x] Modules importable
- [x] debug ≈ 29.37M
- [x] 120M / 300M / 1.3B counts in range
- [x] causal / GQA / KV / overfit / checkpoint tests pass
- [x] debug train no NaN; loss dropped sharply
- [x] text generation works
- [x] README with reproduce commands
- [x] No original external data modified; no large downloads
- [x] No 300M / 1.3B training started
