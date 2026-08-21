"""Training / evaluation metrics helpers."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque


def safe_perplexity(loss: float, max_ppl: float = 1e6) -> float:
    """Compute perplexity with overflow protection."""
    if loss != loss or math.isinf(loss):  # NaN / Inf
        return float("nan")
    # exp(20) ~ 485M; clamp loss before exp
    capped = min(max(loss, 0.0), math.log(max_ppl))
    return float(math.exp(capped))


@dataclass
class SmoothedValue:
    window: int = 50
    values: Deque[float] = field(default_factory=deque)

    def update(self, x: float) -> None:
        self.values.append(x)
        while len(self.values) > self.window:
            self.values.popleft()

    @property
    def mean(self) -> float:
        if not self.values:
            return float("nan")
        return sum(self.values) / len(self.values)


def parameter_norm(parameters) -> float:
    total = 0.0
    for p in parameters:
        if p is None:
            continue
        total += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(total) if total > 0 else 0.0
