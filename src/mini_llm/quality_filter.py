"""Configurable quality filters and basic privacy pattern detection."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

# --- Privacy patterns (fictional / synthetic safe patterns in tests) ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}(?!\d)")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\b")
PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-|AKIA|ghp_|gho_|xox[baprs]-|AIza)[A-Za-z0-9_\-]{8,}\b"
)
ACCESS_TOKEN_RE = re.compile(r"(?i)\b(?:access[_-]?token|api[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{16,}")
PASSWORD_FIELD_RE = re.compile(r"(?i)\bpassword\s*[:=]\s*\S+")
ID_CARD_RE = re.compile(r"\b\d{17}[\dXx]\b")
CREDIT_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")

HTML_JS_RE = re.compile(r"(?i)<script|javascript:|onclick=|document\.cookie")
URL_RE = re.compile(r"https?://[^\s]+")
REPEATED_CHAR_RE = re.compile(r"(.)\1{19,}")
CODE_FENCE_RE = re.compile(r"```")


@dataclass
class FilterConfig:
    min_chars: int = 32
    max_chars: int = 500_000
    max_control_ratio: float = 0.02
    min_visible_ratio: float = 0.85
    max_url_density: float = 0.08  # urls / chars
    max_repeated_line_ratio: float = 0.5
    reject_html_js: bool = True
    reject_private_keys: bool = True
    reject_access_tokens: bool = True
    email_action: str = "redact"  # redact | reject | ignore
    phone_action: str = "redact"
    code_category_names: tuple[str, ...] = ("code",)
    # Code-specific: allow longer lines / higher symbol density
    code_max_line_length: int = 500
    general_max_line_length: int = 2000


@dataclass
class FilterResult:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    privacy_hits: dict[str, int] = field(default_factory=dict)
    redacted_text: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


def _char_stats(text: str) -> dict[str, float]:
    n = max(len(text), 1)
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    hans = sum("\u4e00" <= ch <= "\u9fff" for ch in text)
    punct = sum(not ch.isalnum() and not ch.isspace() for ch in text)
    controls = sum(ord(ch) < 32 and ch not in "\t\n\r" for ch in text)
    visible = sum(ch.isprintable() or ch in "\n\t" for ch in text)
    return {
        "chars": float(len(text)),
        "letter_ratio": letters / n,
        "digit_ratio": digits / n,
        "han_ratio": hans / n,
        "punct_ratio": punct / n,
        "control_ratio": controls / n,
        "visible_ratio": visible / n,
        "est_tokens": len(text) / 3.5,  # rough
    }


def _line_metrics(text: str) -> dict[str, float]:
    lines = text.split("\n")
    if not lines:
        return {"avg_line_len": 0.0, "max_line_len": 0.0, "repeated_line_ratio": 0.0}
    lengths = [len(l) for l in lines]
    from collections import Counter

    counts = Counter(lines)
    repeated = sum(c for l, c in counts.items() if l.strip() and c > 1)
    return {
        "avg_line_len": sum(lengths) / len(lengths),
        "max_line_len": float(max(lengths)),
        "repeated_line_ratio": repeated / max(len(lines), 1),
        "num_lines": float(len(lines)),
        "code_fence_count": float(len(CODE_FENCE_RE.findall(text))),
    }


def scan_privacy(text: str) -> dict[str, int]:
    return {
        "email": len(EMAIL_RE.findall(text)),
        "phone": len(PHONE_RE.findall(text)),
        "ipv4": len(IPV4_RE.findall(text)),
        "private_key": len(PRIVATE_KEY_RE.findall(text)),
        "api_key_prefix": len(API_KEY_PREFIX_RE.findall(text)),
        "access_token": len(ACCESS_TOKEN_RE.findall(text)),
        "password_field": len(PASSWORD_FIELD_RE.findall(text)),
        "id_card_like": len(ID_CARD_RE.findall(text)),
        "credit_card_like": len(CREDIT_CARD_RE.findall(text)),
    }


def _redact(text: str, cfg: FilterConfig) -> str:
    out = text
    if cfg.email_action == "redact":
        out = EMAIL_RE.sub("[EMAIL]", out)
    if cfg.phone_action == "redact":
        out = PHONE_RE.sub("[PHONE]", out)
    out = IPV4_RE.sub("[IPV4]", out)
    return out


def evaluate_document(
    text: str,
    category: str = "general",
    cfg: FilterConfig | None = None,
) -> FilterResult:
    cfg = cfg or FilterConfig()
    reasons: list[str] = []
    if not text or not text.strip():
        return FilterResult(False, ["empty"], scan_privacy(text or ""))

    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return FilterResult(False, ["invalid_utf8"], {})

    stats = _char_stats(text)
    lines = _line_metrics(text)
    privacy = scan_privacy(text)
    metrics = {**stats, **lines, "url_count": float(len(URL_RE.findall(text)))}
    metrics["url_density"] = metrics["url_count"] / max(stats["chars"], 1.0)

    is_code = category in cfg.code_category_names

    if len(text) < cfg.min_chars:
        reasons.append("too_short")
    if len(text) > cfg.max_chars:
        reasons.append("too_long")
    if stats["control_ratio"] > cfg.max_control_ratio:
        reasons.append("control_chars")
    if stats["visible_ratio"] < cfg.min_visible_ratio:
        reasons.append("low_visible_ratio")
    if metrics["url_density"] > cfg.max_url_density:
        reasons.append("url_density")
    if lines["repeated_line_ratio"] > cfg.max_repeated_line_ratio:
        reasons.append("repeated_lines")
    if REPEATED_CHAR_RE.search(text) and not is_code:
        # Long runs of identical chars are common in minified/generated code.
        reasons.append("repeated_chars")
    if cfg.reject_html_js and HTML_JS_RE.search(text) and not is_code:
        reasons.append("html_js")

    max_line = cfg.code_max_line_length if is_code else cfg.general_max_line_length
    if lines["max_line_len"] > max_line and not is_code:
        reasons.append("max_line_length")

    if cfg.reject_private_keys and privacy["private_key"] > 0:
        reasons.append("private_key")
    if cfg.reject_access_tokens and (
        privacy["access_token"] > 0 or privacy["api_key_prefix"] > 0
    ):
        reasons.append("access_token")
    if cfg.email_action == "reject" and privacy["email"] > 0:
        reasons.append("email")
    if cfg.phone_action == "reject" and privacy["phone"] > 0:
        reasons.append("phone")

    accepted = len(reasons) == 0
    redacted = _redact(text, cfg) if accepted else None
    return FilterResult(accepted, reasons, privacy, redacted, metrics)


def filter_config_from_dict(d: dict[str, Any] | None) -> FilterConfig:
    if not d:
        return FilterConfig()
    allowed = set(FilterConfig.__dataclass_fields__)  # type: ignore[attr-defined]
    kwargs = {k: v for k, v in d.items() if k in allowed}
    if "code_category_names" in kwargs and isinstance(kwargs["code_category_names"], list):
        kwargs["code_category_names"] = tuple(kwargs["code_category_names"])
    return FilterConfig(**kwargs)


def safe_rejection_log_entry(
    doc_id: str,
    reasons: list[str],
    privacy: dict[str, int],
    text: str,
) -> dict[str, Any]:
    """Log without dumping full secrets."""
    snippet = text[:80].replace("\n", " ")
    if any(r in {"private_key", "access_token"} for r in reasons):
        snippet = "[REDACTED_SENSITIVE]"
    return {
        "id": doc_id,
        "reasons": reasons,
        "privacy_hits": privacy,
        "snippet": snippet,
        "chars": len(text),
    }
