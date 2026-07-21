"""JSONL tokenization, packing, and streaming packed binary datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from mini_llm.tokenizer import MiniTokenizer


@dataclass
class PackStats:
    documents: int
    raw_chars: int
    total_tokens: int
    avg_tokens_per_doc: float
    skipped_samples: int
    num_blocks: int
    sequence_length: int
    block_length: int
    dtype: str
    tokenizer_path: str
    eos_token_id: int
    vocab_size: int
    tokens_file: str
    remainder_tokens: int


def pack_jsonl_to_bin(
    input_path: str | Path,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    sequence_length: int,
) -> PackStats:
    """Tokenize JSONL, append EOS, concatenate, and cut into (seq+1) blocks.

    Saves:
      - tokens.bin (uint16 memory-mappable)
      - meta.json
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tok = MiniTokenizer.from_file(tokenizer_path)
    eos_id = tok.eos_token_id
    assert eos_id is not None

    all_ids: list[int] = []
    documents = 0
    raw_chars = 0
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(obj, dict) or "text" not in obj:
                skipped += 1
                continue
            text = obj["text"]
            if not isinstance(text, str) or not text.strip():
                skipped += 1
                continue
            ids = tok.encode(text, add_special_tokens=False)
            ids.append(eos_id)
            all_ids.extend(ids)
            documents += 1
            raw_chars += len(text)

    block_length = sequence_length + 1
    total_tokens = len(all_ids)
    usable = (total_tokens // block_length) * block_length
    remainder = total_tokens - usable
    arr = np.asarray(all_ids[:usable], dtype=np.uint16)
    tokens_file = "tokens.bin"
    arr.tofile(output_dir / tokens_file)

    stats = PackStats(
        documents=documents,
        raw_chars=raw_chars,
        total_tokens=total_tokens,
        avg_tokens_per_doc=(total_tokens / documents) if documents else 0.0,
        skipped_samples=skipped,
        num_blocks=usable // block_length,
        sequence_length=sequence_length,
        block_length=block_length,
        dtype="uint16",
        tokenizer_path=str(tokenizer_path),
        eos_token_id=int(eos_id),
        vocab_size=tok.vocab_size,
        tokens_file=tokens_file,
        remainder_tokens=remainder,
    )
    (output_dir / "meta.json").write_text(
        json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return stats


class PackedBinaryDataset(Dataset):
    """Random-access packed dataset: each item is (input_ids, labels)."""

    def __init__(self, data_dir: str | Path) -> None:
        data_dir = Path(data_dir)
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        self.sequence_length = int(meta["sequence_length"])
        self.block_length = int(meta["block_length"])
        self.num_blocks = int(meta["num_blocks"])
        path = data_dir / meta["tokens_file"]
        self.tokens = np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r")
        expected = self.num_blocks * self.block_length
        if len(self.tokens) < expected:
            raise ValueError(f"tokens.bin shorter than meta expects: {len(self.tokens)} < {expected}")

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.block_length
        block = np.asarray(self.tokens[start : start + self.block_length], dtype=np.int64)
        # input: first L tokens; labels: last L tokens (next-token targets aligned)
        input_ids = torch.from_numpy(block[:-1].copy())
        labels = torch.from_numpy(block[1:].copy())
        return input_ids, labels


class StreamingPackedDataset(IterableDataset):
    """Infinite cycling stream over packed blocks (for simple trainers)."""

    def __init__(self, data_dir: str | Path, seed: int = 0) -> None:
        super().__init__()
        self.dataset = PackedBinaryDataset(data_dir)
        self.seed = seed

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        rng = np.random.default_rng(self.seed)
        n = len(self.dataset)
        if n == 0:
            return
        order = np.arange(n)
        while True:
            rng.shuffle(order)
            for i in order:
                yield self.dataset[int(i)]
