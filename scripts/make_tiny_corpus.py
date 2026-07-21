#!/usr/bin/env python3
"""Create a tiny mixed CN/EN/code JSONL corpus for pipeline verification only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED_LINES = [
    "人工智能的主要作用是帮助人类处理信息和做出决策。",
    "机器学习是人工智能的一个重要分支，它通过数据学习模式。",
    "深度学习使用多层神经网络来学习复杂的特征表示。",
    "自然语言处理使计算机能够理解、生成和处理人类语言。",
    "Transformer 架构通过自注意力机制建模序列依赖关系。",
    "Large language models learn next-token prediction from massive text corpora.",
    "Rotary position embeddings encode relative positions without absolute PE tables.",
    "Grouped query attention reduces KV cache size while preserving quality.",
    "def rms_norm(x, weight, eps=1e-5):\n    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight",
    "class CausalLM(nn.Module):\n    def forward(self, input_ids):\n        return self.lm_head(self.blocks(self.embed(input_ids)))",
    "The quick brown fox jumps over the lazy dog while debugging a tokenizer.",
    "梯度累积可以在显存有限时模拟更大的有效 batch size。",
    "bf16 autocast improves throughput on modern NVIDIA GPUs.",
    "KV cache enables efficient autoregressive decoding step by step.",
    "print('hello mini_llm')  # tiny corpus is NOT for training a real LM",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-docs", type=int, default=2000)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for i in range(args.num_docs):
            text = SEED_LINES[i % len(SEED_LINES)]
            # light variation so packing sees slightly different strings
            if i % 17 == 0:
                text = f"{text} #{i}"
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    print(
        f"Wrote {args.num_docs} documents to {args.output}. "
        "WARNING: tiny corpus is for functional verification only; "
        "it cannot train a useful language model."
    )


if __name__ == "__main__":
    main()
