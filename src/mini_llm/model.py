"""Llama-style decoder-only Causal LM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.attention import KVCache
from mini_llm.block import TransformerBlock
from mini_llm.config import ModelConfig
from mini_llm.rms_norm import RMSNorm


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    past_key_values: Optional[list[KVCache]] = None


class MiniLlamaForCausalLM(nn.Module):
    """From-scratch Llama-style Causal LM (not HuggingFace LlamaForCausalLM)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    num_attention_heads=config.num_attention_heads,
                    num_key_value_heads=config.num_key_value_heads,
                    max_position_embeddings=config.max_position_embeddings,
                    rope_theta=config.rope_theta,
                    rms_norm_eps=config.rms_norm_eps,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        # Scale residual projections (o_proj / down_proj) by 1/sqrt(2N)
        for layer in self.layers:
            std = config.initializer_range / (2 * config.num_hidden_layers) ** 0.5
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=std)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[list[KVCache]] = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        """
        Args:
            input_ids: [B, T]
            labels: [B, T] with -100 for ignored (padding) positions
            past_key_values: list of per-layer (k, v)
            use_cache: return updated KV caches

        Returns:
            CausalLMOutput with logits [B, T, V]
        """
        # input_ids: [B, T]
        seq_len = input_ids.shape[1]
        past_len = 0
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = past_key_values[0][0].shape[-2]

        if past_len + seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"sequence length {past_len + seq_len} exceeds "
                f"max_position_embeddings={self.config.max_position_embeddings}"
            )

        # hidden: [B, T, H]
        hidden_states = self.embed_tokens(input_ids)

        presents: list[KVCache] | None = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[i]
            hidden_states, present = layer(
                hidden_states,
                past_key_value=past,
                use_cache=use_cache,
            )
            if use_cache and presents is not None and present is not None:
                presents.append(present)

        hidden_states = self.norm(hidden_states)
        # logits in fp32 for stable softmax / CE
        logits = self.lm_head(hidden_states).float()

        loss = None
        if labels is not None:
            # Labels are expected to already be next-token aligned
            # (see dataset packing: input=block[:-1], labels=block[1:]).
            # This is the shifted next-token cross-entropy; pad positions use -100.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(
            logits=logits,
            loss=loss,
            past_key_values=presents,
        )

    @torch.no_grad()
    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
