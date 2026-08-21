"""Conservative text normalization (preserves code indentation)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

# C0 controls except \t \n \r
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_MULTI_BLANK_RE = re.compile(r"\n{4,}")


@dataclass
class NormalizeConfig:
    unicode_nfc: bool = True
    unify_newlines: bool = True
    strip_controls: bool = True
    collapse_blank_lines: bool = True
    strip_trailing_whitespace: bool = True
    strip_html_tags: bool = False
    # Explicitly NOT done by default: lowercasing, punctuation removal, etc.


def normalize_text(text: str, cfg: NormalizeConfig | None = None) -> str:
    """Deterministic conservative normalization."""
    cfg = cfg or NormalizeConfig()
    if not isinstance(text, str):
        raise TypeError("text must be str")

    if cfg.unicode_nfc:
        text = unicodedata.normalize("NFC", text)

    if cfg.unify_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")

    if cfg.strip_controls:
        text = _CONTROL_RE.sub("", text)

    if cfg.strip_html_tags:
        text = _HTML_TAG_RE.sub("", text)

    if cfg.strip_trailing_whitespace:
        text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))

    if cfg.collapse_blank_lines:
        text = _MULTI_BLANK_RE.sub("\n\n\n", text)

    return text


def normalize_config_from_dict(d: dict[str, Any] | None) -> NormalizeConfig:
    if not d:
        return NormalizeConfig()
    allowed = {f.name for f in NormalizeConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return NormalizeConfig(**{k: v for k, v in d.items() if k in allowed})
