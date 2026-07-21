from __future__ import annotations

import pytest
import torch

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLlamaForCausalLM


def _tiny_config(**kwargs) -> ModelConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    base.update(kwargs)
    return ModelConfig(**base)


def test_forward_shapes_and_tied_embeddings() -> None:
    model = MiniLlamaForCausalLM(_tiny_config())
    ids = torch.randint(0, 128, (2, 7))
    out = model(ids)
    assert out.logits.shape == (2, 7, 128)
    assert out.loss is None
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()


def test_shifted_loss() -> None:
    model = MiniLlamaForCausalLM(_tiny_config())
    # Packing-style alignment: labels[t] = next token for input[t]
    block = torch.randint(0, 128, (2, 9))
    ids = block[:, :-1]
    labels = block[:, 1:].clone()
    labels[:, :2] = -100
    out = model(ids, labels=labels)
    assert out.loss is not None
    assert torch.isfinite(out.loss)

    manual = torch.nn.functional.cross_entropy(
        out.logits.view(-1, 128),
        labels.view(-1),
        ignore_index=-100,
    )
    assert torch.allclose(out.loss, manual, atol=1e-5)


def test_exceeds_max_length() -> None:
    model = MiniLlamaForCausalLM(_tiny_config(max_position_embeddings=8))
    ids = torch.randint(0, 128, (1, 9))
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(ids)
