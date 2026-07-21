#!/usr/bin/env python3
"""Generate text from a checkpoint; optionally verify KV-cache equivalence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_llm.checkpoint import load_checkpoint  # noqa: E402
from mini_llm.config import load_config  # noqa: E402
from mini_llm.generation import generate  # noqa: E402
from mini_llm.model import MiniLlamaForCausalLM  # noqa: E402
from mini_llm.tokenizer import MiniTokenizer  # noqa: E402


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-kv-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-kv-cache", action="store_true")
    parser.add_argument("--tokenizer", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    ckpt = args.checkpoint.resolve()
    cfg = load_config(ckpt / "config.yaml")
    device = select_device()

    tok_path = args.tokenizer or Path(cfg.training.tokenizer_path)
    if not tok_path.is_absolute():
        tok_path = ROOT / tok_path
    tokenizer = MiniTokenizer.from_file(tok_path)

    model = MiniLlamaForCausalLM(cfg.model).to(device)
    meta = load_checkpoint(ckpt, model, map_location=device)
    model.eval()

    ids = tokenizer.encode(args.prompt, add_special_tokens=True)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    result = generate(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        use_kv_cache=args.use_kv_cache,
        return_logits=args.verify_kv_cache,
    )
    text = tokenizer.decode(result.sequences[0].tolist(), skip_special_tokens=True)
    print(text)

    out: dict = {
        "prompt": args.prompt,
        "generated": text,
        "checkpoint_step": meta.get("global_step"),
    }

    if args.verify_kv_cache or args.temperature <= 0:
        # Compare cache vs no-cache under greedy
        set_seed(args.seed)
        with_cache = generate(
            model,
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            use_kv_cache=True,
            return_logits=True,
        )
        set_seed(args.seed)
        no_cache = generate(
            model,
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            use_kv_cache=False,
            return_logits=True,
        )
        tokens_equal = bool(torch.equal(with_cache.sequences, no_cache.sequences))
        max_diff = 0.0
        assert with_cache.logits_steps is not None and no_cache.logits_steps is not None
        for a, b in zip(with_cache.logits_steps, no_cache.logits_steps):
            max_diff = max(max_diff, float((a - b).abs().max().item()))
        out["tokens_equal"] = tokens_equal
        out["logits_max_abs_diff"] = max_diff
        print(f"KV cache tokens_equal={tokens_equal} logits_max_abs_diff={max_diff:.6g}")

    sample_path = ckpt.parent / "sample_generation.json"
    sample_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {sample_path}")


if __name__ == "__main__":
    main()
