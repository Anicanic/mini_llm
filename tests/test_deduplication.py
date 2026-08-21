from __future__ import annotations

from mini_llm.data_manifest import InternalDocument
from mini_llm.deduplication import DedupConfig, deduplicate_documents


def _doc(i: str, text: str, source: str = "s", license: str = "apache-2.0") -> InternalDocument:
    return InternalDocument(
        id=i, text=text, source=source, language="en", category="general", license=license
    )


def test_exact_dedup() -> None:
    docs = [
        _doc("a", "same text content here"),
        _doc("b", "same text content here"),
        _doc("c", "different text content"),
    ]
    kept, stats, groups = deduplicate_documents(docs)
    assert stats.exact_duplicates == 1
    assert len(kept) == 2


def test_near_dedup_small_edit() -> None:
    # Long overlapping prose with a tiny edit; threshold tuned for this fixture.
    base = (
        "Machine learning systems learn statistical patterns from data. "
        "They are widely used in ranking, retrieval, and generation tasks. "
        "Careful evaluation on held-out sets is essential for progress."
    )
    near = (
        "Machine learning systems learn statistical patterns from data. "
        "They are widely used in ranking, retrieval, and generation tasks. "
        "Careful evaluation on held-out sets is essential for research."
    )
    docs = [
        _doc("a", base, license="mit"),
        _doc("b", near, license="unknown"),
    ]
    kept, stats, _ = deduplicate_documents(docs, DedupConfig(simhash_hamming_threshold=6))
    assert len(kept) == 1
    assert kept[0].id == "a"  # better license
    assert stats.near_duplicates >= 1


def test_keep_deterministic() -> None:
    docs = [_doc("z", "hello world again"), _doc("a", "hello world again", license="cc-by")]
    k1, _, _ = deduplicate_documents(docs)
    k2, _, _ = deduplicate_documents(list(reversed(docs)))
    assert [d.id for d in k1] == [d.id for d in k2]
