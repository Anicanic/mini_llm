"""Linear warmup + cosine decay learning-rate schedule."""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from mini_llm.config import TrainingConfig


def build_scheduler(optimizer: Optimizer, cfg: TrainingConfig) -> LambdaLR:
    """Return LambdaLR implementing warmup then cosine to min_lr."""
    warmup = cfg.warmup_steps
    max_steps = max(cfg.max_steps, 1)
    base_lr = cfg.learning_rate
    min_lr = cfg.min_learning_rate
    min_ratio = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        # step is 0-indexed number of optimizer updates already done
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        if step >= max_steps:
            return min_ratio
        progress = (step - warmup) / float(max(1, max_steps - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def get_lr(optimizer: Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])
