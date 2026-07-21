"""Root Mean Square Layer Normalization (RMSNorm)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm: x * rsqrt(mean(x^2) + eps) * weight.

    Args:
        hidden_size: feature dimension.
        eps: numerical stability constant.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # shape: [H]
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        input_dtype = x.dtype
        # Compute in fp32 for stability under bf16/fp16 autocast.
        x_f = x.float()
        # variance: [B, T, 1]
        variance = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f * torch.rsqrt(variance + self.eps)
        return (x_normed * self.weight.float()).to(input_dtype)
