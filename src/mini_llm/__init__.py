"""mini_llm: teaching-grade Llama-style decoder-only Transformer."""

from mini_llm.config import ExperimentConfig, ModelConfig, load_config
from mini_llm.model import CausalLMOutput, MiniLlamaForCausalLM

__all__ = [
    "CausalLMOutput",
    "ExperimentConfig",
    "MiniLlamaForCausalLM",
    "ModelConfig",
    "load_config",
]

__version__ = "0.1.0"
