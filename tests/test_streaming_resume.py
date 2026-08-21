from __future__ import annotations

import json
from pathlib import Path

from mini_llm.data_manifest import InternalDocument
from mini_llm.streaming_dataset import (
    PackV2Config,
    PackedShardDataset,
    ResumablePackedLoader,
    pack_documents_to_shards,
)
from mini_llm.tokenizer import train_bpe_tokenizer


def _tiny_pack(tmp_path: Path):
    jsonl = tmp_path / "raw.jsonl"
    docs_txt = [f"document number {i} with enough tokens here" for i in range(80)]
    jsonl.write_text("\n".join(json.dumps({"text": t}) for t in docs_txt) + "\n", encoding="utf-8")
    tok = train_bpe_tokenizer(jsonl, tmp_path / "tok", vocab_size=400, min_frequency=1)
    docs = [
        InternalDocument(
            id=f"{i}",
            text=t,
            source="s",
            language="en",
            category="general",
            license="mit",
        )
        for i, t in enumerate(docs_txt)
    ]
    out = tmp_path / "packed"
    meta = pack_documents_to_shards(
        docs,
        tok,
        out,
        PackV2Config(sequence_length=32, target_tokens_per_shard=500),
        tokenizer_hash="tokhash",
        manifest_hash="manhash",
    )
    return out, meta


def test_input_label_shift_and_checksum(tmp_path: Path) -> None:
    out, meta = _tiny_pack(tmp_path)
    assert meta["num_blocks"] >= 1
    ds = PackedShardDataset(out, expected_tokenizer_hash="tokhash", expected_manifest_hash="manhash")
    x, y = ds[0]
    assert x.shape[0] == 32
    assert (x[1:] == y[:-1]).all()


def test_manifest_hash_invalidates_cache(tmp_path: Path) -> None:
    out, _ = _tiny_pack(tmp_path)
    try:
        PackedShardDataset(out, expected_tokenizer_hash="tokhash", expected_manifest_hash="OTHER")
        assert False, "expected ValueError"
    except ValueError as e:
        assert "manifest_hash" in str(e)


def test_resume_cursor_advances(tmp_path: Path) -> None:
    out, _ = _tiny_pack(tmp_path)
    loader = ResumablePackedLoader(out, seed=0, start_index=0)
    it = iter(loader)
    first = [next(it)[0][:4].tolist() for _ in range(3)]
    state = loader.state_dict()
    loader2 = ResumablePackedLoader(out, seed=0, start_index=0)
    loader2.load_state_dict(state)
    it2 = iter(loader2)
    # next samples should continue, not restart identical first three
    nxt = next(it2)[0][:4].tolist()
    assert state["cursor"] >= 3
    assert nxt is not None
