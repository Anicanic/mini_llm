from __future__ import annotations

import torch

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLlamaForCausalLM


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = MiniLlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 12))

    with torch.no_grad():
        full = model(ids).logits

        # Prefill first token, then decode with cache
        out = model(ids[:, :1], use_cache=True)
        past = out.past_key_values
        cached_logits = [out.logits[:, -1:, :]]
        for t in range(1, ids.size(1)):
            out = model(ids[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            cached_logits.append(out.logits[:, -1:, :])
        cached = torch.cat(cached_logits, dim=1)

    # Compare last several positions
    assert torch.allclose(full[:, -4:, :], cached[:, -4:, :], atol=1e-4, rtol=1e-4)
