"""BPE tokenizer training and loading via HuggingFace tokenizers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


@dataclass
class TokenizerTrainStats:
    documents: int
    skipped_empty: int
    skipped_bad_json: int
    skipped_missing_text: int
    total_chars: int
    vocab_size: int
    requested_vocab_size: int
    min_frequency: int


def iter_jsonl_texts(path: str | Path) -> tuple[Iterator[str], TokenizerTrainStats]:
    """Yield text fields from JSONL; count skips without modifying the file."""
    path = Path(path)
    counters = {
        "documents": 0,
        "skipped_empty": 0,
        "skipped_bad_json": 0,
        "skipped_missing_text": 0,
        "total_chars": 0,
    }

    def generator() -> Iterator[str]:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    counters["skipped_bad_json"] += 1
                    continue
                if not isinstance(obj, dict) or "text" not in obj:
                    counters["skipped_missing_text"] += 1
                    continue
                text = obj["text"]
                if not isinstance(text, str) or not text.strip():
                    counters["skipped_empty"] += 1
                    continue
                counters["documents"] += 1
                counters["total_chars"] += len(text)
                yield text

    # Stats filled while iterating; caller should exhaust generator first.
    stats = TokenizerTrainStats(
        documents=0,
        skipped_empty=0,
        skipped_bad_json=0,
        skipped_missing_text=0,
        total_chars=0,
        vocab_size=0,
        requested_vocab_size=0,
        min_frequency=0,
    )

    def tracked() -> Iterator[str]:
        for t in generator():
            yield t
        stats.documents = counters["documents"]
        stats.skipped_empty = counters["skipped_empty"]
        stats.skipped_bad_json = counters["skipped_bad_json"]
        stats.skipped_missing_text = counters["skipped_missing_text"]
        stats.total_chars = counters["total_chars"]

    return tracked(), stats


class MiniTokenizer:
    """Thin wrapper around tokenizers.Tokenizer with special-token helpers."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.token_to_id("<pad>")
        self.bos_token_id = tokenizer.token_to_id("<bos>")
        self.eos_token_id = tokenizer.token_to_id("<eos>")
        self.unk_token_id = tokenizer.token_to_id("<unk>")
        if None in (
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.unk_token_id,
        ):
            raise ValueError("tokenizer missing required special tokens")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def save(self, output_dir: str | Path, stats: TokenizerTrainStats | None = None) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(output_dir / "tokenizer.json"))
        config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": 4096,
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "add_bos_token": True,
            "add_eos_token": True,
            "vocab_size": self.vocab_size,
        }
        (output_dir / "tokenizer_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        special = {
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
        }
        (output_dir / "special_tokens_map.json").write_text(
            json.dumps(special, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if stats is not None:
            (output_dir / "train_stats.json").write_text(
                json.dumps(asdict(stats), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    @classmethod
    def from_file(cls, path: str | Path) -> "MiniTokenizer":
        path = Path(path)
        if path.is_dir():
            path = path / "tokenizer.json"
        return cls(Tokenizer.from_file(str(path)))


def train_bpe_tokenizer(
    input_path: str | Path,
    output_dir: str | Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> MiniTokenizer:
    """Train a ByteLevel BPE tokenizer on JSONL {"text": ...} data."""
    texts, stats = iter_jsonl_texts(input_path)
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[
            ("<bos>", tokenizer.token_to_id("<bos>")),
            ("<eos>", tokenizer.token_to_id("<eos>")),
        ],
    )
    stats.vocab_size = tokenizer.get_vocab_size()
    stats.requested_vocab_size = vocab_size
    stats.min_frequency = min_frequency
    mini = MiniTokenizer(tokenizer)
    mini.save(output_dir, stats=stats)
    return mini
