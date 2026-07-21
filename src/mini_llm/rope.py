"""Rotary Position Embedding (RoPE)."""

from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate halves: [..., d] -> cat(-x2, x1)."""
    # x: [..., D]
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key only.

    Args:
        q: [B, H, T, D]
        k: [B, H_kv, T, D]
        cos/sin: [T, D] or [1, 1, T, D]
    """
    if cos.dim() == 2:
        # [T, D] -> [1, 1, T, D]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RotaryEmbedding(torch.nn.Module):
    """Precomputes / caches cos/sin tables for RoPE (Llama-style)."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        # inv_freq: [D/2]
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self._seq_len_cached: int = 0
        self._device_cached: torch.device | None = None

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        # t: [T]
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        # freqs: [T, D/2]
        freqs = torch.outer(t, self.inv_freq.to(device))
        # emb: [T, D]
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos().to(dtype=dtype)
        self._sin_cached = emb.sin().to(dtype=dtype)
        self._seq_len_cached = seq_len
        self._device_cached = device

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int | None = None,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos/sin for positions [offset, offset+seq_len).

        Args:
            x: reference tensor for device/dtype, typically q: [B, H, T, D]
            seq_len: number of positions needed (defaults to x.shape[-2])
            position_offset: starting absolute position (for KV-cache decode)

        Returns:
            cos, sin with shape [seq_len, D]
        """
        if seq_len is None:
            seq_len = x.shape[-2]
        needed = position_offset + seq_len
        if (
            self._cos_cached is None
            or needed > self._seq_len_cached
            or self._device_cached != x.device
        ):
            cache_len = max(needed, self.max_position_embeddings)
            self._build_cache(cache_len, x.device, torch.float32)

        assert self._cos_cached is not None and self._sin_cached is not None
        cos = self._cos_cached[position_offset : position_offset + seq_len].to(dtype=x.dtype)
        sin = self._sin_cached[position_offset : position_offset + seq_len].to(dtype=x.dtype)
        return cos, sin
