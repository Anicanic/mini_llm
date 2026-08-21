from __future__ import annotations

from mini_llm.quality_filter import FilterConfig, evaluate_document, scan_privacy


def test_reject_private_key_fictional() -> None:
    text = "note\n-----BEGIN RSA PRIVATE KEY-----\nFAKEKEY\n-----END RSA PRIVATE KEY-----\n"
    r = evaluate_document(text, category="general")
    assert not r.accepted
    assert "private_key" in r.reasons


def test_email_redact_fictional() -> None:
    text = "Contact us at fake.user@example.test for details about transformers and models."
    r = evaluate_document(text, category="general", cfg=FilterConfig(email_action="redact", min_chars=20))
    assert r.accepted
    assert r.redacted_text is not None
    assert "fake.user@example.test" not in r.redacted_text
    assert "[EMAIL]" in r.redacted_text


def test_code_long_line_not_rejected() -> None:
    line = "x = " + "a" * 300
    text = "def f():\n    " + line + "\n    return x\n"
    r = evaluate_document(text, category="code", cfg=FilterConfig(min_chars=10))
    assert r.accepted


def test_privacy_scan_counts() -> None:
    hits = scan_privacy("mail fake@example.test and 10.0.0.1")
    assert hits["email"] >= 1
    assert hits["ipv4"] >= 1
