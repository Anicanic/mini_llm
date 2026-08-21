from __future__ import annotations

from mini_llm.normalization import NormalizeConfig, normalize_text


def test_normalize_deterministic() -> None:
    text = "Hello\r\nWorld\x00\t  \n\n\n\nDone  "
    a = normalize_text(text)
    b = normalize_text(text)
    assert a == b


def test_code_indentation_preserved() -> None:
    code = "def f():\n    return 1\n"
    assert normalize_text(code) == "def f():\n    return 1\n"


def test_nfc() -> None:
    # e + combining acute vs precomposed
    a = "e\u0301"
    b = "\u00e9"
    assert normalize_text(a, NormalizeConfig(unicode_nfc=True)) == normalize_text(
        b, NormalizeConfig(unicode_nfc=True)
    )
