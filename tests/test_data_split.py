from __future__ import annotations

from mini_llm.data_manifest import InternalDocument
from mini_llm.data_split import SplitConfig, assign_split, check_split_contamination, split_documents


def _doc(i: str, text: str) -> InternalDocument:
    return InternalDocument(
        id=i, text=text, source="s", language="en", category="general", license="mit"
    )


def test_split_reproducible() -> None:
    docs = [_doc(f"{i:04d}", f"doc number {i} with unique content") for i in range(200)]
    cfg = SplitConfig(train=0.98, validation=0.01, test=0.01)
    a = split_documents(docs, cfg)
    b = split_documents(docs, cfg)
    assert a.assignments == b.assignments


def test_duplicate_group_same_split() -> None:
    docs = [
        _doc("g1a", "shared duplicate text aaa"),
        _doc("g1b", "shared duplicate text aaa"),
        _doc("uniq", "totally unique document text bbb"),
    ]
    groups = [["g1a", "g1b"]]
    # Force by using same assign for rep
    cfg = SplitConfig(train=0.5, validation=0.25, test=0.25)
    res = split_documents(docs, cfg, duplicate_groups=groups)
    assert res.assignments["g1a"] == res.assignments["g1b"]


def test_near_dup_contamination_detected() -> None:
    train = [_doc("t1", "abcdefghijklmnopqrstuvwxyz 12345")]
    val = [_doc("v1", "abcdefghijklmnopqrstuvwxyz 12345")]
    pairs = check_split_contamination(train, val, hamming_threshold=3)
    assert len(pairs) >= 1
