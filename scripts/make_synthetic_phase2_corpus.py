#!/usr/bin/env python3
"""Create medium synthetic ZH/EN/code corpus for Phase-2 pipeline validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ZH_TEMPLATES = [
    "人工智能正在改变{domain}领域的研究与工程实践。",
    "机器学习模型通过{data}学习统计规律，并用于{task}。",
    "自然语言处理帮助计算机理解{lang}文本与对话。",
    "深度学习依赖{compute}与优化算法来训练深层网络。",
    "知识蒸馏可以把大模型能力迁移到更小的部署模型。",
]
ZH_FILL = {
    "domain": ["医疗", "交通", "教育", "金融", "制造", "科学"],
    "data": ["标注数据", "无标注语料", "多模态样本", "日志序列"],
    "task": ["分类", "生成", "检索", "翻译"],
    "lang": ["中文", "英文", "中英混合"],
    "compute": ["GPU 集群", "分布式训练", "混合精度计算"],
}

EN_TEMPLATES = [
    "Large language models predict the next token given {context}.",
    "Self-attention aggregates information across {span} positions.",
    "Rotary embeddings encode relative positions in query and key vectors for {task}.",
    "Data quality often matters more than marginal model scale when training {system}.",
    "Evaluation must include held-out validation, not only training loss on {split}.",
]
EN_FILL = {
    "context": ["local context", "long documents", "code and prose", "dialogue history"],
    "span": ["sequence", "windowed", "packed"],
    "task": ["language modeling", "code completion", "translation"],
    "system": ["base models", "retrievers", "rerankers"],
    "split": ["synthetic mixes", "clean corpora", "noisy web text"],
}

CODE_TEMPLATES = [
    "def fib_{n}(n: int) -> int:\n    if n < 2:\n        return n\n    return fib_{n}(n-1) + fib_{n}(n-2)\n",
    "int add_{n}(int a, int b) {{\n  return a + b + {n};\n}}\n",
    "class Stack_{n}:\n    def __init__(self):\n        self._data = []\n    def push(self, x):\n        self._data.append(x)\n        return {n}\n",
    "for (int i = 0; i < {n}; ++i) {{\n  sum += a[i];\n}}\n",
    "# Utility {n}\n```python\nprint('hello', {n})\n```\n",
]

TECH_TEMPLATES = [
    "Transformer block {n} stacks attention and feed-forward layers with residual connections.",
    "BF16 training run {n} improves throughput on modern accelerators while preserving stability.",
    "Packed sequences batch {n} reduces padding waste during language-model pretraining.",
    "Checkpoint {n} stores optimizer state, RNG, and consumed token counters for resume.",
]


def _fill(template: str, fills: dict[str, list[str]], i: int) -> str:
    out = template
    for k, vals in fills.items():
        out = out.replace("{" + k + "}", vals[i % len(vals)])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("data/synthetic/raw"))
    p.add_argument("--docs-per-source", type=int, default=800)
    args = p.parse_args()

    writers = [
        ("chinese_general", "zh", "general", None),
        ("english_general", "en", "general", None),
        ("code", "code", "code", None),
        ("technical_documents", "mixed", "technical", None),
    ]

    for name, lang, cat, _ in writers:
        out = args.output_dir / name / "docs.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for i in range(args.docs_per_source):
                if name == "chinese_general":
                    text = _fill(ZH_TEMPLATES[i % len(ZH_TEMPLATES)], ZH_FILL, i)
                    text = f"{text} 样本编号 {i}。"
                elif name == "english_general":
                    text = _fill(EN_TEMPLATES[i % len(EN_TEMPLATES)], EN_FILL, i)
                    text = f"{text} Sample id={i}."
                elif name == "code":
                    text = CODE_TEMPLATES[i % len(CODE_TEMPLATES)].format(n=i)
                else:
                    text = TECH_TEMPLATES[i % len(TECH_TEMPLATES)].format(n=i)

                # Plant a few exact / near duplicates for dedup validation
                if i > 0 and i % 120 == 0:
                    text = (
                        _fill(ZH_TEMPLATES[0], ZH_FILL, 0)
                        if name == "chinese_general"
                        else text
                    )
                    if name != "chinese_general":
                        # duplicate previous unique style: rewrite as earlier id text
                        pass
                if i > 0 and i % 121 == 0 and name == "english_general":
                    text = _fill(EN_TEMPLATES[0], EN_FILL, 0) + " Sample id=0."
                if i > 0 and i % 122 == 0 and name == "english_general":
                    text = _fill(EN_TEMPLATES[0], EN_FILL, 0) + " Sample id=0. "

                rec = {
                    "text": text,
                    "source": name,
                    "language": lang,
                    "category": cat,
                    "license": "synthetic-cc0",
                    "metadata": {"synthetic": True, "i": i},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"wrote {out}")

    eval_path = Path("data/synthetic/tokenizer_eval_sample.jsonl")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    samples = [
        {"text": "中文标点：你好，世界！数字123与URL https://example.com/a?x=1", "language": "zh"},
        {"text": "English words should stay intact: transformer, attention, gradient.", "language": "en"},
        {
            "text": "def encode(x):\n    return x.strip()\n\nint main() {\n  return 0;\n}\n",
            "language": "code",
        },
        {"text": "Math-ish: α + β = γ, ∑_i x_i^2", "language": "mixed"},
    ]
    eval_path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8"
    )
    print(
        "WARNING: synthetic corpus is for pipeline validation only; "
        "not real pretraining data."
    )


if __name__ == "__main__":
    main()
