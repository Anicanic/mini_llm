from __future__ import annotations

import torch

from mini_llm.rms_norm import RMSNorm


def test_rms_norm_shape() -> None:
    norm = RMSNorm(32)
    x = torch.randn(2, 7, 32)
    y = norm(x)
    assert y.shape == x.shape


def test_rms_norm_weight_init_ones() -> None:
    norm = RMSNorm(16)
    assert torch.allclose(norm.weight, torch.ones_like(norm.weight))


def test_rms_norm_scale() -> None:
    norm = RMSNorm(8, eps=1e-5)
    x = torch.ones(1, 1, 8) * 3.0
    y = norm(x)
    # RMS of constant 3 is 3, so output ~ ones
    assert torch.allclose(y, torch.ones_like(y), atol=1e-5)
