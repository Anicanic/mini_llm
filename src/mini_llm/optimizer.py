"""AdamW parameter groups with selective weight decay."""

from __future__ import annotations

import torch
import torch.nn as nn

from mini_llm.config import TrainingConfig
from mini_llm.rms_norm import RMSNorm


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.AdamW:
    """Create AdamW with decay on Linear/Embedding weights; no decay on norms/bias."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []

    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            full = f"{module_name}.{param_name}" if module_name else param_name
            if param_name.endswith("bias") or isinstance(module, RMSNorm):
                no_decay.append(param)
            elif isinstance(module, (nn.Linear, nn.Embedding)):
                decay.append(param)
            elif param_name == "weight":
                # fallback
                decay.append(param)
            else:
                no_decay.append(param)
            _ = full  # kept for potential debug logging

    # Deduplicate (tied embeddings share storage)
    def unique(params: list[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
        seen: set[int] = set()
        out: list[torch.nn.Parameter] = []
        for p in params:
            i = id(p)
            if i not in seen:
                seen.add(i)
                out.append(p)
        return out

    decay_u = unique(decay)
    no_decay_u = unique(no_decay)
    # Remove overlap (prefer no_decay)
    decay_ids = {id(p) for p in no_decay_u}
    decay_u = [p for p in decay_u if id(p) not in decay_ids]

    groups = [
        {"params": decay_u, "weight_decay": cfg.weight_decay},
        {"params": no_decay_u, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )
