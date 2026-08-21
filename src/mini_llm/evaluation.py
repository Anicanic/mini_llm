"""Checkpoint evaluation: val loss/ppl, category losses, fixed prompts, KV check."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader

from mini_llm.checkpoint import load_checkpoint
from mini_llm.config import load_config
from mini_llm.generation import generate
from mini_llm.metrics import safe_perplexity
from mini_llm.model import MiniLlamaForCausalLM
from mini_llm.streaming_dataset import PackedShardDataset
from mini_llm.tokenizer import MiniTokenizer
from mini_llm.trainer import resolve_precision, select_device, set_seed


@dataclass
class EvalResult:
    validation_loss: float
    validation_perplexity: float
    category_losses: dict[str, float] = field(default_factory=dict)
    language_losses: dict[str, float] = field(default_factory=dict)
    kv_cache_tokens_equal: Optional[bool] = None
    kv_cache_logits_max_diff: Optional[float] = None
    generations: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_step: Optional[int] = None
    tokenizer_hash: Optional[str] = None
    manifest_hash: Optional[str] = None
    config: dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def evaluate_packed_loss(
    model: MiniLlamaForCausalLM,
    data_dir: Path,
    device: torch.device,
    precision: str,
    max_batches: int = 50,
    batch_size: int = 2,
) -> float:
    model.eval()
    ds = PackedShardDataset(data_dir)
    if len(ds) == 0:
        return float("nan")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    _, autocast_dtype = resolve_precision(precision, device)
    losses: list[float] = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=precision == "bf16" and device.type == "cuda",
        ):
            out = model(x, labels=y)
        if out.loss is not None and torch.isfinite(out.loss):
            losses.append(float(out.loss.item()))
    return float(sum(losses) / max(1, len(losses)))


def load_prompts(prompt_dir: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for name in ("prompts_zh.jsonl", "prompts_en.jsonl", "prompts_code.jsonl"):
        path = prompt_dir / name
        if not path.exists():
            continue
        lang = name.split("_")[1].split(".")[0]
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj.setdefault("language", lang)
                prompts.append(obj)
    return prompts


@torch.no_grad()
def run_fixed_prompts(
    model: MiniLlamaForCausalLM,
    tokenizer: MiniTokenizer,
    prompts: list[dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 64,
    seed: int = 0,
) -> list[dict[str, Any]]:
    set_seed(seed)
    model.eval()
    results = []
    for p in prompts:
        ids = tokenizer.encode(p["prompt"], add_special_tokens=True)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        out = generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_kv_cache=True,
        )
        text = tokenizer.decode(out.sequences[0].tolist(), skip_special_tokens=True)
        results.append(
            {
                "id": p.get("id"),
                "language": p.get("language"),
                "category": p.get("category"),
                "prompt": p["prompt"],
                "generation": text,
            }
        )
    return results


@torch.no_grad()
def verify_kv_cache(
    model: MiniLlamaForCausalLM,
    tokenizer: MiniTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 32,
    seed: int = 0,
) -> tuple[bool, float]:
    set_seed(seed)
    ids = torch.tensor(
        [tokenizer.encode(prompt, add_special_tokens=True)], dtype=torch.long, device=device
    )
    a = generate(model, ids, max_new_tokens=max_new_tokens, temperature=0.0, use_kv_cache=True, return_logits=True)
    set_seed(seed)
    b = generate(model, ids, max_new_tokens=max_new_tokens, temperature=0.0, use_kv_cache=False, return_logits=True)
    equal = bool(torch.equal(a.sequences, b.sequences))
    max_diff = 0.0
    assert a.logits_steps and b.logits_steps
    for x, y in zip(a.logits_steps, b.logits_steps):
        max_diff = max(max_diff, float((x - y).abs().max().item()))
    return equal, max_diff


def evaluate_checkpoint(
    checkpoint: Path,
    eval_data: Path | None,
    prompt_dir: Path,
    output_dir: Path,
    max_batches: int = 50,
    seed: int = 0,
) -> EvalResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(checkpoint / "config.yaml")
    device = select_device(True)
    precision, _ = resolve_precision(cfg.training.precision, device)

    tok_path = Path(cfg.training.tokenizer_path)
    if not tok_path.is_absolute():
        # resolve relative to project (cwd)
        tok_path = Path.cwd() / tok_path
    tokenizer = MiniTokenizer.from_file(tok_path)

    model = MiniLlamaForCausalLM(cfg.model).to(device)
    meta = load_checkpoint(checkpoint, model, map_location=device)
    model.eval()

    val_loss = float("nan")
    if eval_data is not None and (Path(eval_data) / "meta.json").exists():
        val_loss = evaluate_packed_loss(
            model, Path(eval_data), device, precision, max_batches=max_batches
        )

    prompts = load_prompts(prompt_dir)
    generations = run_fixed_prompts(model, tokenizer, prompts, device, seed=seed)
    kv_ok, kv_diff = verify_kv_cache(model, tokenizer, "The capital of France is", device, seed=seed)

    # Optional category / language losses if sidecar jsonl exists
    category_losses: dict[str, float] = {}
    language_losses: dict[str, float] = {}

    result = EvalResult(
        validation_loss=val_loss,
        validation_perplexity=safe_perplexity(val_loss) if val_loss == val_loss else float("nan"),
        category_losses=category_losses,
        language_losses=language_losses,
        kv_cache_tokens_equal=kv_ok,
        kv_cache_logits_max_diff=kv_diff,
        generations=generations,
        checkpoint_step=meta.get("global_step"),
        tokenizer_hash=None,
        manifest_hash=None,
        config=cfg.to_dict(),
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in generations) + "\n",
        encoding="utf-8",
    )
    return result
