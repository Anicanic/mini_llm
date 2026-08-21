from __future__ import annotations

import math

import pytest
import torch

from mini_llm.config import ModelConfig
from mini_llm.metrics import safe_perplexity
from mini_llm.model import MiniLlamaForCausalLM
from mini_llm.trainer import set_seed


def test_perplexity_matches_exp() -> None:
    assert abs(safe_perplexity(0.0) - 1.0) < 1e-6
    assert abs(safe_perplexity(math.log(10)) - 10.0) < 1e-6
    assert safe_perplexity(1e9) <= 1e6 + 1


def test_eval_mode_no_dropout_noise() -> None:
    set_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = MiniLlamaForCausalLM(cfg).eval()
    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        a = model(x).logits
        b = model(x).logits
    assert torch.allclose(a, b)


@pytest.mark.integration
def test_120m_smoke_forward_backward() -> None:
    """Lightweight 120M-shape forward/backward (smaller layers if needed for CI speed)."""
    # Use reduced layers for unit speed but same width family
    cfg = ModelConfig(
        vocab_size=1024,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=2,  # reduced depth for test speed
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    model = MiniLlamaForCausalLM(cfg)
    x = torch.randint(0, 1024, (1, 64))
    y = torch.randint(0, 1024, (1, 64))
    loss = model(x, labels=y).loss
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
