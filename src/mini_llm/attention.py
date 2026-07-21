"""Grouped Query Attention with RoPE and optional KV cache."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.rope import RotaryEmbedding, apply_rotary_pos_emb

# past_key_values entry: (key, value) each [B, H_kv, T_past, D]
KVCache = tuple[torch.Tensor, torch.Tensor]


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads to match query heads for GQA.

    Args:
        hidden_states: [B, H_kv, T, D]
        n_rep: num_attention_heads // num_key_value_heads

    Returns:
        [B, H_kv * n_rep, T, D]
    """
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, head_dim = hidden_states.shape
    # [B, H_kv, 1, T, D] -> [B, H_kv, n_rep, T, D] -> [B, H_kv*n_rep, T, D]
    hidden_states = hidden_states[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, head_dim)
    return hidden_states.reshape(bsz, n_kv * n_rep, slen, head_dim)


class GroupedQueryAttention(nn.Module):
    """Multi-head / grouped-query self-attention (no bias)."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        max_position_embeddings: int,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=max_position_embeddings,
            base=rope_theta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        """
        Args:
            hidden_states: [B, T, H]
            attention_mask: unused for full causal SDPA; reserved for padding
            past_key_value: optional (k, v) cache
            use_cache: if True, return updated cache

        Returns:
            attn_output: [B, T, H]
            present_key_value: optional cache
        """
        bsz, seq_len, _ = hidden_states.shape

        # q: [B, T, H] -> [B, H_q, T, D]
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(
            1, 2
        )

        past_len = 0 if past_key_value is None else past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(query_states, seq_len=seq_len, position_offset=past_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # Concatenate along time: [B, H_kv, T_past+T, D]
            key_states = torch.cat([past_key_value[0], key_states], dim=-2)
            value_states = torch.cat([past_key_value[1], value_states], dim=-2)

        present: Optional[KVCache] = (key_states, value_states) if use_cache else None

        # Expand KV for GQA: [B, H_q, T_total, D]
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # Prefer SDPA causal path; avoid building [B,H,T,T] masks.
        # When decoding with cache (q_len==1, kv_len>1), is_causal must be False:
        # a single query may attend to all past keys (already constrained by history).
        q_len = query_states.shape[-2]
        kv_len = key_states.shape[-2]
        if q_len == kv_len:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=True,
            )
        else:
            # Incremental decode: query attends to full KV prefix (no extra mask needed).
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )

        # [B, H, T, D] -> [B, T, H]
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output, present
