from __future__ import annotations

import torch

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLlamaForCausalLM


def test_early_logits_invariant_to_future_tokens() -> None:
    """Positions before a divergence must not see future token changes."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = MiniLlamaForCausalLM(cfg)
    model.eval()

    prefix = torch.randint(0, 64, (1, 6))
    a = torch.cat([prefix, torch.tensor([[1, 2, 3]])], dim=1)
    b = torch.cat([prefix, torch.tensor([[9, 8, 7]])], dim=1)

    with torch.no_grad():
        logits_a = model(a).logits
        logits_b = model(b).logits

    # First 6 positions (indices 0..5) should match; position 5 predicts token 6
    assert torch.allclose(logits_a[:, :6, :], logits_b[:, :6, :], atol=1e-5, rtol=1e-5)
