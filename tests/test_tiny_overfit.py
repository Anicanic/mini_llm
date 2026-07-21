from __future__ import annotations

import torch

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLlamaForCausalLM
from mini_llm.trainer import set_seed


def test_tiny_overfit_short_sequence() -> None:
    """A tiny model should memorize a short repeated sequence quickly."""
    set_seed(42)
    cfg = ModelConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = MiniLlamaForCausalLM(cfg)
    # Fixed short sequence; labels already next-token aligned
    seq = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    input_ids = seq[:, :-1].repeat(4, 1)
    labels = seq[:, 1:].repeat(4, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    model.train()
    with torch.no_grad():
        initial = float(model(input_ids, labels=labels).loss.item())
    assert initial < 20.0 and initial == initial  # finite

    losses = []
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids, labels=labels).loss
        assert loss is not None
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < initial * 0.5
    assert losses[-1] < 1.0

    # Greedy decode from prefix should recover the sequence
    model.eval()
    prefix = seq[:, :3]
    generated = prefix.clone()
    with torch.no_grad():
        for _ in range(5):
            logits = model(generated).logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
    assert torch.equal(generated[0], seq[0])
