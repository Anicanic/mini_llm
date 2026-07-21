from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from mini_llm.checkpoint import load_checkpoint, save_checkpoint
from mini_llm.config import ExperimentConfig, GenerationConfig, ModelConfig, TrainingConfig
from mini_llm.model import MiniLlamaForCausalLM
from mini_llm.optimizer import build_optimizer
from mini_llm.scheduler import build_scheduler, get_lr
from mini_llm.trainer import set_seed


def _make_cfg(tmp_path: Path) -> ExperimentConfig:
    model = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )
    training = TrainingConfig(
        sequence_length=8,
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=20,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=5,
        output_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "runs"),
        data_dir=str(tmp_path),
        precision="fp32",
    )
    return ExperimentConfig(model=model, training=training, generation=GenerationConfig())


def test_checkpoint_resume_reproducible(tmp_path: Path) -> None:
    set_seed(123)
    cfg = _make_cfg(tmp_path)

    block = torch.randint(0, 64, (32, 9))
    x = block[:, :-1]
    y = block[:, 1:]
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    def run_train(model, opt, sched, n_steps: int) -> list[float]:
        model.train()
        losses: list[float] = []
        it = iter(loader)
        for _ in range(n_steps):
            try:
                batch_x, batch_y = next(it)
            except StopIteration:
                it = iter(loader)
                batch_x, batch_y = next(it)
            opt.zero_grad(set_to_none=True)
            out = model(batch_x, labels=batch_y)
            assert out.loss is not None
            out.loss.backward()
            opt.step()
            sched.step()
            losses.append(float(out.loss.item()))
        return losses

    model = MiniLlamaForCausalLM(cfg.model)
    opt = build_optimizer(model, cfg.training)
    sched = build_scheduler(opt, cfg.training)
    run_train(model, opt, sched, 6)

    step_after = 6
    lr_after = get_lr(opt)
    ckpt = tmp_path / "ckpt"
    save_checkpoint(ckpt, model, opt, sched, cfg, global_step=step_after, consumed_tokens=100)

    # Reference continuation without reload
    ref_losses = run_train(model, opt, sched, 4)

    # Restore and continue under same RNG / opt / sched state
    model2 = MiniLlamaForCausalLM(cfg.model)
    opt2 = build_optimizer(model2, cfg.training)
    sched2 = build_scheduler(opt2, cfg.training)
    meta = load_checkpoint(ckpt, model2, opt2, sched2)
    assert meta["global_step"] == step_after
    assert abs(get_lr(opt2) - lr_after) < 1e-12

    restored_losses = run_train(model2, opt2, sched2, 4)
    for a, b in zip(ref_losses, restored_losses):
        assert abs(a - b) < 1e-5
