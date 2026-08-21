# mini_llm

Teaching-grade **Llama-style decoder-only Transformer** implemented from scratch in PyTorch.

The goal is readability: every core component (RMSNorm, RoPE, GQA, SwiGLU, Pre-Norm blocks, KV cache, packing, trainer) lives in a small, annotated module—not behind `transformers.LlamaForCausalLM`.

> **Important:** the bundled tiny corpus is for **pipeline / unit-test verification only**. It cannot train a useful language model.

## Current Status

- Installable Python package with a from-scratch decoder-only LM, tokenizer utilities, data packing, training, generation, checkpointing, and evaluation.
- Verified test suite: `43 passed` on the local development environment.
- Debug 30M training and 120M smoke training have been run locally, but both use tiny/synthetic data and should be treated as reproducibility checks, not model quality.
- Large generated artifacts (`checkpoints/`, `runs/`, packed data, tokenizer artifacts, `.safetensors`, `.pt`) are intentionally ignored by git.
- Real 100M-token pilot training is blocked until licensed real corpus data is prepared.

## Features

- Token embedding + tied LM head
- RMSNorm, RoPE, Grouped Query Attention, SwiGLU MLP
- Pre-Norm Transformer blocks
- Causal LM training with packed JSONL data
- KV-cache generation (greedy / temperature / top-k / top-p / repetition penalty)
- Single-GPU trainer: AdamW, cosine+warmup, grad accum, bf16 autocast, TensorBoard, checkpoint resume
- Configs: 30M (debug), 120M, 300M, 1.3B
- DDP flag reserved; FSDP / DeepSpeed / multi-node are **out of scope** for this stage

## Project layout

```text
mini_llm/
├── configs/           # YAML model + training configs
├── scripts/           # CLI entrypoints
├── src/mini_llm/      # library code
├── tests/             # pytest suite
├── data/              # corpora / tokenizer / packed bins (generated)
└── checkpoints/       # training outputs
```

## Environment

```bash
cd mini_llm
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
# Prefer a CUDA build matching your driver, e.g.:
# pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python scripts/inspect_environment.py
```

Requires Python ≥ 3.11. CUDA GPU + bf16 are preferred for the debug 30M run; tests can run on CPU.

## Quick Start

```bash
cd mini_llm
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
pytest -q
```

## Reproduce a Tiny Trainable Run

```bash
cd mini_llm
source .venv/bin/activate

# 1) Environment report
python scripts/inspect_environment.py

# 2) Tiny mixed CN/EN/code corpus (NOT for real LM training)
python scripts/make_tiny_corpus.py --output data/debug/train.jsonl

# 3) Train BPE tokenizer
python scripts/train_tokenizer.py \
  --input data/debug/train.jsonl \
  --output-dir data/debug/tokenizer \
  --vocab-size 8192

# 4) Pack into binary blocks
python scripts/prepare_dataset.py \
  --input data/debug/train.jsonl \
  --tokenizer data/debug/tokenizer/tokenizer.json \
  --output-dir data/debug/packed \
  --sequence-length 512

# 5) Unit tests
pytest -q

# 6) Parameter counts (1.3B uses meta device — no full allocation)
python scripts/count_parameters.py --config configs/debug_30m.yaml
python scripts/count_parameters.py --all

# 7) Debug 30M training only (300M / 1.3B training is blocked)
python scripts/train.py --config configs/debug_30m.yaml

# 8) Resume a few more steps
python scripts/train.py \
  --config configs/debug_30m.yaml \
  --resume checkpoints/debug_30m/latest \
  --max-steps 220

# 9) Generate
python scripts/generate.py \
  --checkpoint checkpoints/debug_30m/latest \
  --prompt "人工智能的主要作用是" \
  --max-new-tokens 64 \
  --temperature 0.0 \
  --verify-kv-cache
```

Expected behavior: loss should drop sharply on the tiny corpus and generation should run, but generated text is usually memorized or low quality. This confirms the training loop and model plumbing, not language-model usefulness.

## Model configs

| Config | Target size | Train in this stage? |
|--------|-------------|----------------------|
| `configs/debug_30m.yaml` | ~30M | Yes (short smoke run) |
| `configs/train_120m_smoke.yaml` | ~105M with synthetic tokenizer | Yes (short synthetic smoke only) |
| `configs/train_120m_pilot.yaml` | ~120M class | Blocked until real corpus is ready; requires `--allow-pilot` |
| `configs/small_120m.yaml` | ~120M | Legacy count/train config |
| `configs/medium_300m.yaml` | ~300M | No (count params only) |
| `configs/target_1p3b.yaml` | ~1.2–1.35B | No (meta count only) |

## Architecture

```text
token ids
  → Embedding
  → N × Pre-Norm Block
        RMSNorm → GQA + RoPE → residual
        RMSNorm → SwiGLU MLP → residual
  → Final RMSNorm
  → Tied LM Head → logits
```

Training attention uses `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)` and avoids materializing a full `[B,H,T,T]` mask. KV-cache decode uses incremental forwards with correct RoPE offsets.

## Phase 2 (data / tokenizer / 120M smoke)

Phase-2 adds a real-data-oriented pipeline (manifest → normalize → filter/privacy → dedup → split → mixture → packed v2), tokenizer v2 comparison, fixed eval prompts, and 120M smoke training.

```bash
# Synthetic pipeline validation (NOT real pretraining data)
python scripts/make_synthetic_phase2_corpus.py
python scripts/normalize_corpus.py --input data/synthetic/raw/chinese_general \
  --output data/synthetic/normalized/chinese_general/docs.jsonl \
  --source chinese_general --language zh --category general --license synthetic-cc0
# ... repeat for other sources, then:
python scripts/run_data_pipeline.py
python scripts/train_tokenizer_v2.py --inputs data/processed/*/train/docs.jsonl \
  --output-root artifacts/tokenizer_v2 --vocab-sizes 16384 24000 32000
python scripts/evaluate_tokenizer.py
python scripts/prepare_dataset_v2.py --input data/processed \
  --tokenizer artifacts/tokenizer_v2/vocab_16384/tokenizer.json \
  --output-dir data/packed_v2/smoke_train --sequence-length 448 \
  --manifest data/processed/corpus_manifest.yaml
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/train_120m_smoke.yaml
```

Readiness: `reports/phase2_readiness_report.md` (current status `BLOCKED_REAL_CORPUS` until licensed real data is provided).
`train_120m_pilot.yaml` requires `--allow-pilot` and will refuse otherwise.

## GitHub Publishing Notes

- Do not commit local checkpoints or training runs. Use GitHub Releases, Git LFS, or a model hub if weights need to be shared later.
- Keep the repository focused on reproducible code, tests, configs, tiny/synthetic examples, and reports.
- Choose a license before making a public release. No license has been selected in this checkout.
- See `docs/GITHUB_RELEASE_CHECKLIST.md` before creating the GitHub repository.

## Teaching Note

This repository is intentionally small and explicit. Prefer reading `src/mini_llm/*.py` in this order:

`rms_norm.py` → `rope.py` → `attention.py` → `mlp.py` → `block.py` → `model.py` → `dataset.py` → `trainer.py` → `generation.py`

