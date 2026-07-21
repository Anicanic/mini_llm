from __future__ import annotations

from pathlib import Path

import pytest

from mini_llm.config import ModelConfig, estimate_num_parameters, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_debug_config() -> None:
    cfg = load_config(ROOT / "configs/debug_30m.yaml")
    assert cfg.model.hidden_size == 512
    assert cfg.model.num_key_value_heads == 4
    assert cfg.training.max_steps == 200
    assert cfg.model.head_dim == 64


def test_invalid_gqa_raises() -> None:
    with pytest.raises(ValueError):
        ModelConfig(
            vocab_size=100,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=3,
            max_position_embeddings=32,
        )


def test_estimate_params_positive() -> None:
    cfg = load_config(ROOT / "configs/debug_30m.yaml")
    n = estimate_num_parameters(cfg.model)
    assert 25_000_000 <= n <= 35_000_000
