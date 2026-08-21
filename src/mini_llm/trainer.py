"""Single-GPU trainer with grad accum, bf16, TensorBoard, resume."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from mini_llm.checkpoint import load_checkpoint, save_checkpoint, update_latest_symlink
from mini_llm.config import ExperimentConfig
from mini_llm.dataset import PackedBinaryDataset
from mini_llm.metrics import SmoothedValue, parameter_norm, safe_perplexity
from mini_llm.model import MiniLlamaForCausalLM
from mini_llm.optimizer import build_optimizer
from mini_llm.scheduler import build_scheduler, get_lr
from mini_llm.streaming_dataset import PackedShardDataset

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_precision(requested: str, device: torch.device) -> tuple[str, torch.dtype]:
    """Return (precision_name, autocast_dtype). Fallback bf16 -> fp32 when unsupported."""
    if requested == "bf16":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return "bf16", torch.bfloat16
        LOGGER.warning(
            "bf16 requested but not supported on this device; falling back to fp32"
        )
        return "fp32", torch.float32
    return "fp32", torch.float32


@dataclass
class TrainSummary:
    final_step: int
    final_loss: float
    initial_loss: float
    consumed_tokens: int
    peak_memory_bytes: int
    peak_memory_gb: float
    precision: str
    device: str
    avg_tokens_per_sec: float
    history: list[dict[str, Any]]


class _NoOpSummaryWriter:
    """Fallback writer used when TensorBoard is unavailable."""

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _make_summary_writer(log_dir: Path):
    """Create a TensorBoard writer without importing TensorFlow."""

    try:
        # TensorBoard prefers real TensorFlow when it is installed. In this
        # environment TensorFlow/protobuf can emit noisy compatibility tracebacks
        # during import, while PyTorch scalar logging only needs TensorBoard's stub.
        import sys
        import types

        sys.modules.setdefault(
            "tensorboard.compat.notf",
            types.ModuleType("tensorboard.compat.notf"),
        )
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=str(log_dir))
    except Exception as exc:  # pragma: no cover - depends on optional package state
        LOGGER.warning("TensorBoard disabled: %s", exc)
        return _NoOpSummaryWriter()


class Trainer:
    """Minimal teaching trainer (single process; ddp flag reserved)."""

    def __init__(self, config: ExperimentConfig, project_root: str | Path | None = None) -> None:
        self.config = config
        self.project_root = Path(project_root) if project_root else Path.cwd()
        tcfg = config.training
        if tcfg.ddp:
            LOGGER.warning("training.ddp=true is reserved; running single-process only")

        # Resolve schedule from token budget if provided.
        tcfg.max_steps = tcfg.resolve_max_steps()
        tcfg.warmup_steps = tcfg.resolve_warmup_steps()

        set_seed(tcfg.seed)
        self.device = select_device(True)
        self.precision, self.autocast_dtype = resolve_precision(tcfg.precision, self.device)

        self.model = MiniLlamaForCausalLM(config.model).to(self.device)
        self.optimizer = build_optimizer(self.model, tcfg)
        self.scheduler = build_scheduler(self.optimizer, tcfg)

        data_dir = self._resolve(tcfg.data_dir)
        self.dataset = self._open_dataset(data_dir)
        self.loader = DataLoader(
            self.dataset,
            batch_size=tcfg.micro_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=int(getattr(tcfg, "num_workers", 0) or 0),
            pin_memory=self.device.type == "cuda",
        )
        self.eval_loader = None
        if tcfg.eval_data_dir:
            eval_dir = self._resolve(tcfg.eval_data_dir)
            if (eval_dir / "meta.json").exists():
                self.eval_loader = DataLoader(
                    self._open_dataset(eval_dir),
                    batch_size=tcfg.micro_batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                )

        self.global_step = 0
        self.consumed_tokens = 0
        self.output_dir = self._resolve(tcfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = self._resolve(tcfg.log_dir)
        self.writer = _make_summary_writer(self.log_dir)
        self.history: list[dict[str, Any]] = []
        self.initial_loss: Optional[float] = None
        self._tokens_per_sec_ema: float = 0.0
        self._smooth_loss = SmoothedValue(50)
        self._metrics_path = (
            self._resolve(tcfg.metrics_jsonl) if tcfg.metrics_jsonl else self.log_dir / "metrics.jsonl"
        )
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def _open_dataset(self, data_dir: Path):
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        if "shards" in meta:
            return PackedShardDataset(data_dir)
        return PackedBinaryDataset(data_dir)

    def _resolve(self, path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    def maybe_resume(self, resume_path: str | None = None) -> None:
        path = resume_path if resume_path is not None else self.config.training.resume
        if not path:
            return
        ckpt = self._resolve(path)
        if not ckpt.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {ckpt}")
        meta = load_checkpoint(
            ckpt,
            self.model,
            self.optimizer,
            self.scheduler,
            map_location=self.device,
        )
        self.global_step = int(meta["global_step"])
        self.consumed_tokens = int(meta["consumed_tokens"])
        LOGGER.info(
            "Resumed from %s at step=%d consumed_tokens=%d lr=%.6e",
            ckpt,
            self.global_step,
            self.consumed_tokens,
            get_lr(self.optimizer),
        )

    def _save(self) -> Path:
        step_dir = self.output_dir / f"step_{self.global_step:06d}"
        save_checkpoint(
            step_dir,
            self.model,
            self.optimizer,
            self.scheduler,
            self.config,
            self.global_step,
            self.consumed_tokens,
        )
        update_latest_symlink(self.output_dir, step_dir)
        return step_dir

    @torch.no_grad()
    def evaluate(self, num_batches: int) -> float:
        self.model.eval()
        losses: list[float] = []
        loader = self.eval_loader if self.eval_loader is not None else self.loader
        it = iter(loader)
        for _ in range(num_batches):
            try:
                input_ids, labels = next(it)
            except StopIteration:
                break
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.precision == "bf16",
            ):
                out = self.model(input_ids, labels=labels)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))
        self.model.train()
        return float(sum(losses) / max(1, len(losses)))

    def _abort_nonfinite(
        self,
        loss: torch.Tensor,
        grad_norm: float | None,
        input_ids: torch.Tensor,
    ) -> None:
        diag = {
            "global_step": self.global_step,
            "loss": float(loss.detach().float().cpu()) if loss.numel() == 1 else None,
            "lr": get_lr(self.optimizer),
            "grad_norm": grad_norm,
            "input_token_min": int(input_ids.min().item()),
            "input_token_max": int(input_ids.max().item()),
            "recent_history": self.history[-10:],
        }
        path = self.output_dir / f"nonfinite_diag_step_{self.global_step}.json"
        path.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(
            f"Non-finite loss at step {self.global_step}; diagnostics saved to {path}"
        )

    def train(self) -> TrainSummary:
        tcfg = self.config.training
        self.model.train()
        data_iter = iter(self.loader)
        tokens_per_micro = tcfg.micro_batch_size * tcfg.sequence_length
        step_times: list[float] = []
        last_loss = float("nan")

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        LOGGER.info(
            "Start training device=%s precision=%s params=%d steps=%d->%d",
            self.device,
            self.precision,
            self.model.num_parameters(),
            self.global_step,
            tcfg.max_steps,
        )

        while self.global_step < tcfg.max_steps:
            step_t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses: list[float] = []

            for _micro in range(tcfg.gradient_accumulation_steps):
                try:
                    input_ids, labels = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.loader)
                    input_ids, labels = next(data_iter)

                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=self.precision == "bf16",
                ):
                    out = self.model(input_ids, labels=labels)
                    loss = out.loss
                    assert loss is not None
                    loss = loss / tcfg.gradient_accumulation_steps

                if not torch.isfinite(loss):
                    self._abort_nonfinite(loss * tcfg.gradient_accumulation_steps, None, input_ids)

                loss.backward()
                micro_losses.append(float(loss.detach().float().item() * tcfg.gradient_accumulation_steps))
                self.consumed_tokens += tokens_per_micro

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), tcfg.max_grad_norm
            )
            grad_norm_f = float(grad_norm)
            if not math.isfinite(grad_norm_f):
                self._abort_nonfinite(
                    torch.tensor(sum(micro_losses) / len(micro_losses)),
                    grad_norm_f,
                    input_ids,
                )

            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            last_loss = float(sum(micro_losses) / len(micro_losses))
            if self.initial_loss is None:
                self.initial_loss = last_loss

            step_dt = time.perf_counter() - step_t0
            step_times.append(step_dt)
            tokens_this_step = tokens_per_micro * tcfg.gradient_accumulation_steps
            tps = tokens_this_step / max(step_dt, 1e-8)
            self._tokens_per_sec_ema = (
                tps if self._tokens_per_sec_ema == 0 else 0.9 * self._tokens_per_sec_ema + 0.1 * tps
            )

            eval_loss = None
            if self.global_step % tcfg.eval_interval == 0:
                eval_loss = self.evaluate(tcfg.eval_batches)
                self.writer.add_scalar("loss/eval", eval_loss, self.global_step)

            if self.global_step % tcfg.log_interval == 0 or self.global_step == tcfg.max_steps:
                lr = get_lr(self.optimizer)
                self._smooth_loss.update(last_loss)
                pnorm = parameter_norm(self.model.parameters())
                mem_alloc = mem_res = peak = 0.0
                if self.device.type == "cuda":
                    mem_alloc = torch.cuda.memory_allocated(self.device) / 1024**3
                    mem_res = torch.cuda.memory_reserved(self.device) / 1024**3
                    peak = torch.cuda.max_memory_allocated(self.device) / 1024**3
                eval_ppl = safe_perplexity(eval_loss) if eval_loss is not None else None
                record = {
                    "step": self.global_step,
                    "loss": last_loss,
                    "smoothed_loss": self._smooth_loss.mean,
                    "lr": lr,
                    "grad_norm": grad_norm_f,
                    "param_norm": pnorm,
                    "tokens_per_sec": self._tokens_per_sec_ema,
                    "step_time": step_dt,
                    "consumed_tokens": self.consumed_tokens,
                    "eval_loss": eval_loss,
                    "eval_perplexity": eval_ppl,
                    "gpu_allocated_gb": mem_alloc,
                    "gpu_reserved_gb": mem_res,
                    "gpu_peak_gb": peak,
                }
                self.history.append(record)
                with self._metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
                self.writer.add_scalar("loss/train", last_loss, self.global_step)
                self.writer.add_scalar("loss/train_smooth", self._smooth_loss.mean, self.global_step)
                self.writer.add_scalar("lr", lr, self.global_step)
                self.writer.add_scalar("grad_norm", grad_norm_f, self.global_step)
                self.writer.add_scalar("param_norm", pnorm, self.global_step)
                self.writer.add_scalar("tokens_per_sec", self._tokens_per_sec_ema, self.global_step)
                self.writer.add_scalar("step_time", step_dt, self.global_step)
                self.writer.add_scalar("consumed_tokens", self.consumed_tokens, self.global_step)
                if eval_loss is not None:
                    self.writer.add_scalar("loss/eval", eval_loss, self.global_step)
                    self.writer.add_scalar("ppl/eval", eval_ppl, self.global_step)
                LOGGER.info(
                    "step=%d loss=%.6f smooth=%.6f lr=%.6e grad_norm=%.4f tokens/s=%.1f "
                    "step_time=%.3fs consumed=%d eval=%s ppl=%s",
                    self.global_step,
                    last_loss,
                    self._smooth_loss.mean,
                    lr,
                    grad_norm_f,
                    self._tokens_per_sec_ema,
                    step_dt,
                    self.consumed_tokens,
                    f"{eval_loss:.6f}" if eval_loss is not None else "-",
                    f"{eval_ppl:.2f}" if eval_ppl is not None else "-",
                )

            if self.global_step % tcfg.save_interval == 0 or self.global_step == tcfg.max_steps:
                ckpt = self._save()
                LOGGER.info("Saved checkpoint %s", ckpt)

        peak_bytes = 0
        if self.device.type == "cuda":
            peak_bytes = int(torch.cuda.max_memory_allocated(self.device))
        avg_tps = float(np.mean([h["tokens_per_sec"] for h in self.history])) if self.history else 0.0
        summary = TrainSummary(
            final_step=self.global_step,
            final_loss=last_loss,
            initial_loss=float(self.initial_loss if self.initial_loss is not None else last_loss),
            consumed_tokens=self.consumed_tokens,
            peak_memory_bytes=peak_bytes,
            peak_memory_gb=peak_bytes / (1024**3),
            precision=self.precision,
            device=str(self.device),
            avg_tokens_per_sec=avg_tps,
            history=self.history[-20:],
        )
        (self.output_dir / "train_summary.json").write_text(
            json.dumps(asdict(summary), indent=2) + "\n",
            encoding="utf-8",
        )
        self.writer.close()
        return summary
