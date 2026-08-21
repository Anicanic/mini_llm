"""Corpus manifest schema, hashing, and I/O helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml


@dataclass
class CorpusSource:
    name: str
    path: str
    language: str
    category: str
    license: str
    redistributable: bool
    format: str = "jsonl"  # jsonl | jsonl.gz | txt | directory | parquet
    description: str = ""
    sha256: str | None = None
    raw_bytes: int | None = None
    raw_documents: int | None = None
    filtered_bytes: int | None = None
    filtered_documents: int | None = None
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CorpusManifest:
    version: str = "2"
    mixture_name: str = ""
    sources: list[CorpusSource] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def load(cls, path: str | Path) -> "CorpusManifest":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        sources = [CorpusSource(**s) for s in raw.get("sources", [])]
        return cls(
            version=str(raw.get("version", "2")),
            mixture_name=str(raw.get("mixture_name", "")),
            sources=sources,
            notes=str(raw.get("notes", "")),
        )


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stable_document_id(
    text: str,
    source: str,
    path_hint: str = "",
) -> str:
    """Deterministic id from pre-normalization content + provenance."""
    payload = f"{source}\0{path_hint}\0{text}".encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(payload).hexdigest()[:32]


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_jsonable(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hash_bytes(blob)


def manifest_hash(manifest: CorpusManifest) -> str:
    return hash_jsonable(manifest.to_dict())


@dataclass
class InternalDocument:
    id: str
    text: str
    source: str
    language: str
    category: str
    license: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def write_jsonl(docs: Iterator[InternalDocument] | list[InternalDocument], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc.to_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[InternalDocument]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield InternalDocument(
                id=obj["id"],
                text=obj["text"],
                source=obj.get("source", "unknown"),
                language=obj.get("language", "unknown"),
                category=obj.get("category", "general"),
                license=obj.get("license", "unknown"),
                metadata=obj.get("metadata") or {},
            )


def write_stats(path: Path, stats: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
