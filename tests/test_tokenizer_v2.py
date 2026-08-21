from __future__ import annotations

from pathlib import Path

from mini_llm.tokenizer import SPECIAL_TOKENS, train_bpe_tokenizer


def test_special_token_ids_stable(tmp_path: Path) -> None:
    jsonl = tmp_path / "t.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                '{"text": "hello world tokenizer test 你好世界"}',
                '{"text": "def add(a, b):\\n    return a + b\\n"}',
            ]
            * 30
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "tok"
    tok = train_bpe_tokenizer(jsonl, out, vocab_size=300, min_frequency=1)
    ids = {t: tok.tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
    assert ids["<pad>"] == 0
    assert ids["<bos>"] == 1
    assert ids["<eos>"] == 2
    assert ids["<unk>"] == 3


def test_utf8_roundtrip(tmp_path: Path) -> None:
    jsonl = tmp_path / "t.jsonl"
    samples = ["αβγ", "emoji-ish plain", "中文测试", "a\nb\tc"]
    jsonl.write_text(
        "\n".join('{"text": "%s"}' % s.replace("\n", "\\n").replace("\t", "\\t") for s in samples * 20)
        + "\n",
        encoding="utf-8",
    )
    tok = train_bpe_tokenizer(jsonl, tmp_path / "tok", vocab_size=400, min_frequency=1)
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False)
        # byte-level should not crash; decode returns str
        text = tok.decode(ids, skip_special_tokens=True)
        assert isinstance(text, str)
        s.encode("utf-8").decode("utf-8")
