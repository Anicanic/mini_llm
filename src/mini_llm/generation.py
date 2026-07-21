"""Text generation with optional KV cache and sampling controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from mini_llm.model import MiniLlamaForCausalLM


@dataclass
class GenerateResult:
    sequences: torch.Tensor  # [B, T_total]
    logits_steps: Optional[list[torch.Tensor]] = None  # each [B, V] last-token logits


def _apply_repetition_penalty(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    if penalty == 1.0:
        return logits
    # logits: [B, V], input_ids: [B, T]
    for batch_idx in range(logits.size(0)):
        unique = torch.unique(input_ids[batch_idx])
        scores = logits[batch_idx, unique]
        scores = torch.where(scores > 0, scores / penalty, scores * penalty)
        logits[batch_idx, unique] = scores
    return logits


def _top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    # logits: [B, V]
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k)
        min_keep = values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_keep, torch.full_like(logits, float("-inf")), logits)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        mask = cumulative > top_p
        # keep at least the first token
        mask[:, 1:] = mask[:, :-1].clone()
        mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model: MiniLlamaForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    use_kv_cache: bool = True,
    return_logits: bool = False,
) -> GenerateResult:
    """Autoregressive generation.

    temperature <= 0 implies greedy decoding.
    """
    model.eval()
    device = next(model.parameters()).device
    sequences = input_ids.to(device)
    logits_steps: list[torch.Tensor] = []

    if use_kv_cache:
        past = None
        # Prefill
        out = model(sequences, past_key_values=None, use_cache=True)
        past = out.past_key_values
        next_logits = out.logits[:, -1, :]
        if return_logits:
            logits_steps.append(next_logits.detach().clone())

        for _ in range(max_new_tokens):
            logits = next_logits
            logits = _apply_repetition_penalty(logits, sequences, repetition_penalty)
            if temperature is not None and temperature > 0:
                logits = logits / temperature
                logits = _top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            sequences = torch.cat([sequences, next_token], dim=-1)
            out = model(next_token, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_logits = out.logits[:, -1, :]
            if return_logits:
                logits_steps.append(next_logits.detach().clone())
    else:
        for _ in range(max_new_tokens):
            out = model(sequences, use_cache=False)
            logits = out.logits[:, -1, :]
            if return_logits:
                logits_steps.append(logits.detach().clone())
            logits = _apply_repetition_penalty(logits, sequences, repetition_penalty)
            if temperature is not None and temperature > 0:
                logits = logits / temperature
                logits = _top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            sequences = torch.cat([sequences, next_token], dim=-1)

    return GenerateResult(
        sequences=sequences,
        logits_steps=logits_steps if return_logits else None,
    )
