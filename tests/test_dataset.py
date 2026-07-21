from __future__ import annotations

import json
from pathlib import Path

from mini_llm.dataset import PackedBinaryDataset, pack_jsonl_to_bin
from mini_llm.tokenizer import train_bpe_tokenizer


def test_pack_and_load(tmp_path: Path) -> None:
    jsonl = tmp_path / "train.jsonl"
    docs = [
        {"text": "hello world from mini_llm packing test"},
        {"text": "another document about transformers and rope"},
        {"text": "第三个中文文档用于测试分词与拼接"},
    ] * 20
    jsonl.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(jsonl, tok_dir, vocab_size=200, min_frequency=1)

    out_dir = tmp_path / "packed"
    stats = pack_jsonl_to_bin(jsonl, tok_dir / "tokenizer.json", out_dir, sequence_length=32)
    assert stats.documents == len(docs)
    assert stats.num_blocks >= 1
    assert stats.skipped_samples == 0

    ds = PackedBinaryDataset(out_dir)
    assert len(ds) == stats.num_blocks
    x, y = ds[0]
    assert x.shape == (32,)
    assert y.shape == (32,)
    # next-token alignment within the block
    assert (x[1:] == y[:-1]).all()
