"""Packed dataset v2 with sharded mmap files, checksums, and resume cursors."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from mini_llm.data_manifest import InternalDocument, hash_bytes, write_stats
from mini_llm.tokenizer import MiniTokenizer


@dataclass
class PackV2Config:
    sequence_length: int = 512
    target_tokens_per_shard: int = 10_000_000
    dtype: str = "uint32"


@dataclass
class ShardInfo:
    name: str
    tokens_file: str
    num_tokens: int
    num_blocks: int
    sha256: str
    boundaries_file: str | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_documents_to_shards(
    documents: Iterator[InternalDocument] | list[InternalDocument],
    tokenizer: MiniTokenizer,
    output_dir: Path,
    cfg: PackV2Config,
    tokenizer_hash: str,
    manifest_hash: str,
) -> dict[str, Any]:
    """Pack docs with EOS into shards of (seq_len+1) blocks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    block_len = cfg.sequence_length + 1
    eos = tokenizer.eos_token_id
    assert eos is not None

    buffer: list[int] = []
    boundaries: list[int] = []  # absolute token indices of doc starts in stream
    abs_pos = 0
    shard_idx = 0
    shards: list[ShardInfo] = []
    docs = 0
    total_tokens = 0
    skipped = 0

    def flush_shard(force: bool = False) -> None:
        nonlocal buffer, boundaries, shard_idx, abs_pos
        usable = (len(buffer) // block_len) * block_len
        if usable == 0 and not force:
            return
        if usable == 0:
            return
        # Resume: skip complete verified shards
        name = f"shard_{shard_idx:05d}"
        tokens_path = output_dir / f"{name}.bin"
        meta_path = output_dir / f"{name}.json"
        if tokens_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("sha256") == _sha256_file(tokens_path):
                    shards.append(ShardInfo(**{k: meta[k] for k in ShardInfo.__dataclass_fields__}))
                    # drop consumed tokens from buffer
                    buffer = buffer[usable:]
                    boundaries = [b - usable for b in boundaries if b >= usable]
                    abs_pos = len(buffer)  # reset relative — simplify: clear boundaries for next
                    boundaries = []
                    shard_idx += 1
                    return
            except Exception:
                pass

        arr = np.asarray(buffer[:usable], dtype=np.dtype(cfg.dtype))
        tmp = tokens_path.with_suffix(".bin.tmp")
        arr.tofile(tmp)
        os.replace(tmp, tokens_path)
        digest = _sha256_file(tokens_path)
        info = ShardInfo(
            name=name,
            tokens_file=tokens_path.name,
            num_tokens=usable,
            num_blocks=usable // block_len,
            sha256=digest,
            boundaries_file=None,
        )
        meta = asdict(info)
        meta_tmp = meta_path.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        shards.append(info)
        buffer = buffer[usable:]
        boundaries = []
        shard_idx += 1

    for doc in documents:
        if not doc.text.strip():
            skipped += 1
            continue
        ids = tokenizer.encode(doc.text, add_special_tokens=False)
        ids.append(eos)
        boundaries.append(abs_pos)
        buffer.extend(ids)
        abs_pos += len(ids)
        docs += 1
        total_tokens += len(ids)
        if len(buffer) >= cfg.target_tokens_per_shard:
            flush_shard(False)

    flush_shard(True)
    remainder = len(buffer)

    meta = {
        "sequence_length": cfg.sequence_length,
        "block_length": block_len,
        "dtype": cfg.dtype,
        "documents": docs,
        "skipped": skipped,
        "total_tokens": total_tokens,
        "remainder_tokens": remainder,
        "num_blocks": sum(s.num_blocks for s in shards),
        "shards": [asdict(s) for s in shards],
        "tokenizer_hash": tokenizer_hash,
        "manifest_hash": manifest_hash,
        "eos_token_id": int(eos),
        "vocab_size": tokenizer.vocab_size,
    }
    write_stats(output_dir / "meta.json", meta)
    return meta


class PackedShardDataset(Dataset):
    """Random-access packed blocks across verified shards."""

    def __init__(self, data_dir: str | Path, expected_tokenizer_hash: str | None = None,
                 expected_manifest_hash: str | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        if expected_tokenizer_hash and self.meta.get("tokenizer_hash") != expected_tokenizer_hash:
            raise ValueError(
                "tokenizer_hash mismatch — refuse to reuse packed cache. "
                f"cached={self.meta.get('tokenizer_hash')} expected={expected_tokenizer_hash}"
            )
        if expected_manifest_hash and self.meta.get("manifest_hash") != expected_manifest_hash:
            raise ValueError(
                "manifest_hash mismatch — refuse to reuse packed cache. "
                f"cached={self.meta.get('manifest_hash')} expected={expected_manifest_hash}"
            )
        self.sequence_length = int(self.meta["sequence_length"])
        self.block_length = int(self.meta["block_length"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.shards: list[tuple[np.memmap, int]] = []
        self.index: list[tuple[int, int]] = []  # (shard_i, block_i)
        for s in self.meta["shards"]:
            path = self.data_dir / s["tokens_file"]
            digest = _sha256_file(path)
            if digest != s["sha256"]:
                raise ValueError(f"checksum failed for {path}: {digest} != {s['sha256']}")
            mm = np.memmap(path, dtype=self.dtype, mode="r")
            n_blocks = int(s["num_blocks"])
            shard_i = len(self.shards)
            self.shards.append((mm, n_blocks))
            for b in range(n_blocks):
                self.index.append((shard_i, b))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_i, block_i = self.index[idx]
        mm, _ = self.shards[shard_i]
        start = block_i * self.block_length
        block = np.asarray(mm[start : start + self.block_length], dtype=np.int64)
        return torch.from_numpy(block[:-1].copy()), torch.from_numpy(block[1:].copy())


class ResumablePackedLoader(IterableDataset):
    """Deterministic shuffle with resume cursor over packed blocks."""

    def __init__(
        self,
        data_dir: str | Path,
        seed: int = 0,
        start_index: int = 0,
        expected_tokenizer_hash: str | None = None,
        expected_manifest_hash: str | None = None,
    ) -> None:
        super().__init__()
        self.dataset = PackedShardDataset(
            data_dir,
            expected_tokenizer_hash=expected_tokenizer_hash,
            expected_manifest_hash=expected_manifest_hash,
        )
        self.seed = seed
        self.cursor = start_index

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self.cursor, "seed": self.seed}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = int(state["cursor"])
        self.seed = int(state.get("seed", self.seed))

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        n = len(self.dataset)
        if n == 0:
            return
        epoch = 0
        while True:
            rng = np.random.default_rng(self.seed + epoch)
            order = rng.permutation(n)
            start = self.cursor % n if epoch == 0 else 0
            # On first epoch after resume, skip to cursor
            if epoch == 0 and self.cursor >= n:
                # advance epochs
                epoch = self.cursor // n
                start = self.cursor % n
                rng = np.random.default_rng(self.seed + epoch)
                order = rng.permutation(n)
            for pos in range(start, n):
                idx = int(order[pos])
                self.cursor = epoch * n + pos + 1
                yield self.dataset[idx]
            epoch += 1
            start = 0


def tokenizer_file_hash(path: Path) -> str:
    return hash_bytes(path.read_bytes())
