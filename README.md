# mini_llm

Teaching-grade **Llama-style decoder-only Transformer** implemented from scratch in PyTorch.

The goal is readability: every core component (RMSNorm, RoPE, GQA, SwiGLU, Pre-Norm blocks, KV cache, packing, trainer) lives in a small, annotated module—not behind `transformers.LlamaForCausalLM`.

> **Important:** the bundled tiny corpus is for **pipeline / unit-test verification only**. It cannot train a useful language model.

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

## Reproduce the debug experiment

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

## Model configs

| Config | Target size | Train in this stage? |
|--------|-------------|----------------------|
| `configs/debug_30m.yaml` | ~30M | Yes (short smoke run) |
| `configs/small_120m.yaml` | ~120M | No |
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

## License / teaching note

This repository is intentionally small and explicit. Prefer reading `src/mini_llm/*.py` in this order:

`rms_norm.py` → `rope.py` → `attention.py` → `mlp.py` → `block.py` → `model.py` → `dataset.py` → `trainer.py` → `generation.py`
