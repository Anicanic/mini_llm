"""YAML experiment configuration loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1.0e-5
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass
class TrainingConfig:
    sequence_length: int = 512
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_steps: int = 200
    learning_rate: float = 3.0e-4
    min_learning_rate: float = 3.0e-5
    warmup_steps: int = 20
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    max_grad_norm: float = 1.0
    precision: str = "bf16"
    log_interval: int = 5
    eval_interval: int = 50
    save_interval: int = 100
    seed: int = 20260720
    data_dir: str = "data/debug/packed"
    tokenizer_path: str = "data/debug/tokenizer/tokenizer.json"
    output_dir: str = "checkpoints/debug_30m"
    log_dir: str = "runs/debug_30m"
    eval_batches: int = 4
    resume: str | None = None
    ddp: bool = False  # reserved; FSDP / multi-node out of scope
    # Phase-2 optional fields
    target_train_tokens: int | None = None
    target_validation_tokens: int | None = None
    warmup_ratio: float | None = None
    world_size: int = 1
    num_workers: int = 0
    metrics_jsonl: str | None = None
    eval_data_dir: str | None = None
    prompt_dir: str = "eval"

    def __post_init__(self) -> None:
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError(f"unsupported precision: {self.precision}")
        if self.micro_batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch sizes must be >= 1")
        if self.max_steps < 1 and self.target_train_tokens is None:
            raise ValueError("max_steps must be >= 1 or target_train_tokens set")
        if self.warmup_ratio is not None and self.warmup_steps == 20:
            # allow ratio to override when max_steps known later
            pass

    def tokens_per_optimizer_step(self) -> int:
        return (
            self.micro_batch_size
            * self.sequence_length
            * self.gradient_accumulation_steps
            * self.world_size
        )

    def resolve_max_steps(self) -> int:
        if self.target_train_tokens is not None:
            import math

            tps = max(1, self.tokens_per_optimizer_step())
            return int(math.ceil(self.target_train_tokens / tps))
        return self.max_steps

    def resolve_warmup_steps(self) -> int:
        if self.warmup_ratio is not None:
            return max(1, int(self.resolve_max_steps() * self.warmup_ratio))
        return self.warmup_steps


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    use_kv_cache: bool = True


@dataclass
class ExperimentConfig:
    model: ModelConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _filter_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment YAML into typed dataclasses."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict) or "model" not in raw:
        raise ValueError(f"invalid config (missing model section): {path}")

    model = ModelConfig(**_filter_kwargs(ModelConfig, raw["model"]))
    training = TrainingConfig(**_filter_kwargs(TrainingConfig, raw.get("training", {})))
    generation = GenerationConfig(**_filter_kwargs(GenerationConfig, raw.get("generation", {})))
    return ExperimentConfig(model=model, training=training, generation=generation)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Write experiment config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False, allow_unicode=True)


def estimate_num_parameters(model: ModelConfig) -> int:
    """Closed-form parameter count for tied Llama-style MiniLlama."""
    h = model.hidden_size
    i = model.intermediate_size
    v = model.vocab_size
    n = model.num_hidden_layers
    n_heads = model.num_attention_heads
    n_kv = model.num_key_value_heads
    head_dim = h // n_heads

    embed = v * h
    # per layer: attn (q,k,v,o) + 2 RMSNorm + SwiGLU (gate, up, down)
    attn = h * (n_heads * head_dim) + 2 * (n_kv * head_dim) * h + h * h
    mlp = 3 * h * i
    norms = 2 * h
    per_layer = attn + mlp + norms
    final_norm = h
    # tied LM head: no extra params
    return embed + n * per_layer + final_norm
