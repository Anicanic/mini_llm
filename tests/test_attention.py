from __future__ import annotations

import torch

from mini_llm.attention import GroupedQueryAttention, repeat_kv


def test_gqa_shapes() -> None:
    attn = GroupedQueryAttention(
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    x = torch.randn(2, 5, 64)
    out, cache = attn(x, use_cache=True)
    assert out.shape == (2, 5, 64)
    assert cache is not None
    k, v = cache
    assert k.shape == (2, 2, 5, 8)  # H_kv=2, D=8
    assert v.shape == (2, 2, 5, 8)


def test_repeat_kv() -> None:
    x = torch.randn(1, 2, 3, 4)
    y = repeat_kv(x, 4)
    assert y.shape == (1, 8, 3, 4)


def test_kv_cache_grows() -> None:
    attn = GroupedQueryAttention(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    x1 = torch.randn(1, 3, 32)
    _, cache = attn(x1, use_cache=True)
    x2 = torch.randn(1, 1, 32)
    _, cache2 = attn(x2, past_key_value=cache, use_cache=True)
    assert cache2 is not None
    assert cache2[0].shape[-2] == 4
