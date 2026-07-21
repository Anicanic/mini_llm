"""Pre-Norm Transformer block."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mini_llm.attention import GroupedQueryAttention, KVCache
from mini_llm.mlp import SwiGLUMLP
from mini_llm.rms_norm import RMSNorm


class TransformerBlock(nn.Module):
    """Pre-Norm block: x + Attn(RMSNorm(x)); x + MLP(RMSNorm(x))."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        max_position_embeddings: int,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = GroupedQueryAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        # hidden_states: [B, T, H]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, present = self.self_attn(
            hidden_states,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states, present
