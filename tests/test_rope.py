from __future__ import annotations

import torch

from mini_llm.rope import RotaryEmbedding, apply_rotary_pos_emb, rotate_half


def test_rope_preserves_shape() -> None:
    rope = RotaryEmbedding(dim=16, max_position_embeddings=64)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 8, 16)
    cos, sin = rope(q, seq_len=8, position_offset=0)
    q2, k2 = apply_rotary_pos_emb(q, k, cos, sin)
    assert q2.shape == q.shape
    assert k2.shape == k.shape


def test_rotate_half_shape() -> None:
    x = torch.randn(1, 2, 4, 8)
    assert rotate_half(x).shape == x.shape


def test_rope_position_offset() -> None:
    """Offset positions should match slicing from a longer embedding."""
    rope = RotaryEmbedding(dim=8, max_position_embeddings=32)
    q = torch.randn(1, 1, 4, 8)
    k = torch.randn(1, 1, 4, 8)

    cos_full, sin_full = rope(q, seq_len=8, position_offset=0)
    cos_off, sin_off = rope(q, seq_len=4, position_offset=4)

    assert torch.allclose(cos_off, cos_full[4:8])
    assert torch.allclose(sin_off, sin_full[4:8])

    q_a, _ = apply_rotary_pos_emb(q, k, cos_full[4:8], sin_full[4:8])
    q_b, _ = apply_rotary_pos_emb(q, k, cos_off, sin_off)
    assert torch.allclose(q_a, q_b, atol=1e-6)
