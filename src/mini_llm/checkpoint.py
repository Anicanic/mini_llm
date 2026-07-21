"""Checkpoint save / load (model safetensors + full training state)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from mini_llm.config import ExperimentConfig, save_config


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    config: ExperimentConfig,
    global_step: int,
    consumed_tokens: int,
) -> Path:
    """Save model + optimizer/scheduler/RNG/config for exact resume."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Deduplicate tied weights (embed_tokens / lm_head) for safetensors.
    state: dict[str, torch.Tensor] = {}
    seen: dict[int, str] = {}
    for k, v in model.state_dict().items():
        tensor = v.detach().cpu().contiguous()
        ptr = tensor.data_ptr()
        if ptr in seen:
            # Skip duplicate storage; reload will re-tie via config.
            continue
        seen[ptr] = k
        state[k] = tensor
    # Ensure lm_head exists even when tied (clone once for file completeness).
    if "lm_head.weight" not in state and "embed_tokens.weight" in state:
        # Prefer keeping embed; load_model_weights + tie handles sharing.
        pass
    save_file(state, str(path / "model.safetensors"))

    rng_state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state["cuda"] = torch.cuda.get_rng_state_all()

    train_state = {
        "global_step": global_step,
        "consumed_tokens": consumed_tokens,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": rng_state,
    }
    torch.save(train_state, path / "train_state.pt")
    save_config(config, path / "config.yaml")
    meta = {
        "global_step": global_step,
        "consumed_tokens": consumed_tokens,
        "model_file": "model.safetensors",
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def load_model_weights(model: torch.nn.Module, path: str | Path) -> None:
    path = Path(path)
    weights_path = path / "model.safetensors" if path.is_dir() else path
    state = load_file(str(weights_path))
    # Re-tie lm_head if only embed_tokens was saved.
    if "lm_head.weight" not in state and "embed_tokens.weight" in state:
        missing = model.load_state_dict(state, strict=False)
        if hasattr(model, "lm_head") and hasattr(model, "embed_tokens"):
            model.lm_head.weight = model.embed_tokens.weight  # type: ignore[assignment]
        unexpected = [k for k in missing.unexpected_keys if k != "lm_head.weight"]
        missing_keys = [k for k in missing.missing_keys if k != "lm_head.weight"]
        if unexpected or missing_keys:
            raise RuntimeError(
                f"load_state_dict mismatch missing={missing_keys} unexpected={unexpected}"
            )
    else:
        model.load_state_dict(state, strict=True)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore model (+ optional optimizer/scheduler/RNG). Returns meta dict."""
    path = Path(path)
    if path.is_symlink() or path.name == "latest":
        path = path.resolve()

    load_model_weights(model, path)
    train_state_path = path / "train_state.pt"
    if not train_state_path.exists():
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        return meta

    train_state = torch.load(train_state_path, map_location=map_location, weights_only=False)
    if optimizer is not None and "optimizer" in train_state:
        optimizer.load_state_dict(train_state["optimizer"])
    if scheduler is not None and "scheduler" in train_state:
        scheduler.load_state_dict(train_state["scheduler"])

    rng = train_state.get("rng")
    if rng is not None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch_state = rng["torch"]
        if not isinstance(torch_state, torch.Tensor):
            torch_state = torch.as_tensor(bytearray(torch_state), dtype=torch.uint8)
        elif torch_state.dtype != torch.uint8:
            torch_state = torch_state.to(dtype=torch.uint8)
        torch.random.set_rng_state(torch_state.cpu().contiguous())
        if "cuda" in rng and torch.cuda.is_available():
            cuda_states = rng["cuda"]
            fixed = []
            for s in cuda_states:
                if not isinstance(s, torch.Tensor):
                    s = torch.as_tensor(bytearray(s), dtype=torch.uint8)
                elif s.dtype != torch.uint8:
                    s = s.to(dtype=torch.uint8)
                fixed.append(s.cpu().contiguous())
            torch.cuda.set_rng_state_all(fixed)

    return {
        "global_step": int(train_state["global_step"]),
        "consumed_tokens": int(train_state["consumed_tokens"]),
        "model_file": "model.safetensors",
    }


def update_latest_symlink(output_dir: str | Path, checkpoint_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir).resolve()
    latest = output_dir / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(checkpoint_dir)
