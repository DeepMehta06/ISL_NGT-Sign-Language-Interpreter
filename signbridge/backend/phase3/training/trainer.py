"""Training engine: AdamW (pose side and T5 side at different LRs) + warmup/inverse-sqrt
+ bf16 autocast (T5 overflows in fp16) + grad accumulation
+ grad checkpointing + grad clipping + label smoothing + checkpoint/resume.

Hard-stop policy (docs/phases/PHASE_3.md): CUDA is required to train at all;
an OOM or any unexpected exception logs full context (stage, batch, shapes,
RAM/VRAM, traceback, config) to the run's error log, persists a FAILED
state, and re-raises — nothing is silently downgraded, skipped, or retried.
"""

from __future__ import annotations

import json
import random
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from backend.core.logger import get_logger
from backend.phase3.constants import (
    ADAM_BETAS,
    ADAM_EPS,
    GRADIENT_ACCUMULATION_STEPS,
    GRADIENT_CLIP_NORM,
    POSE_PEAK_LR,
    T5_MODEL_NAME,
    T5_PEAK_LR,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.models.translator import Phase3Translator
from backend.phase3.training.losses import build_translation_loss
from backend.phase3.training.scheduler import WarmupInverseSqrtScheduler

logger = get_logger(__name__)


class HardStopError(RuntimeError):
    """Raised to abort the whole pipeline; never caught-and-continued."""


@dataclass
class TrainerConfig:
    max_epochs: int
    grad_accum_steps: int = GRADIENT_ACCUMULATION_STEPS
    grad_clip_norm: float = GRADIENT_CLIP_NORM
    log_every_n_steps: int = 50
    early_stopping_patience: int = 10
    extra: dict = field(default_factory=dict)


def _mem_snapshot(device: str) -> dict:
    snap = {
        "ram_used_gb": psutil.virtual_memory().used / 1e9,
        "ram_total_gb": psutil.virtual_memory().total / 1e9,
    }
    if device == "cuda" and torch.cuda.is_available():
        snap["vram_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
        snap["vram_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
        snap["vram_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9
    return snap


class Trainer:
    def __init__(
        self,
        model: Phase3Translator,
        tokenizer: Phase3Tokenizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        run_dir: Path,
        config: TrainerConfig,
        device: str,
    ):
        if device != "cuda" or not torch.cuda.is_available():
            raise HardStopError(
                "Training requires CUDA and none is available. Per project policy this is a hard "
                "stop — CPU is never silently substituted for a training stage."
            )
        self.device = device
        self.model = model.to(device)
        self.model.set_gradient_checkpointing(True)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.run_dir = Path(run_dir)
        self.config = config

        self.optimizer = AdamW(
            [
                {"params": self.model.pose_parameters(), "lr_scale": 1.0},
                {
                    "params": self.model.t5_parameters(),
                    "lr_scale": T5_PEAK_LR / POSE_PEAK_LR,
                },
            ],
            lr=POSE_PEAK_LR,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
            weight_decay=WEIGHT_DECAY,
        )
        self.scheduler = WarmupInverseSqrtScheduler(
            self.optimizer, peak_lr=POSE_PEAK_LR, warmup_steps=WARMUP_STEPS
        )
        self.loss_fn = build_translation_loss(tokenizer.pad_token_id)

        self.global_step = 0  # optimizer steps (not micro-batches)
        self.epoch = 0
        self.best_val_bleu4 = -1.0
        self.epochs_without_improvement = 0

        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)

    def _log_error(self, stage: str, batch: dict | None, exc: Exception) -> None:
        err = {
            "stage": stage,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "exception": repr(exc),
            "traceback": traceback.format_exc(),
            "mem": _mem_snapshot(self.device),
        }
        if batch is not None:
            err["batch_shapes"] = {
                k: (list(v.shape) if hasattr(v, "shape") else None)
                for k, v in batch.items()
            }
        err_path = self.run_dir / "logs" / f"error_{int(time.time())}.json"
        with open(err_path, "w") as f:
            json.dump(err, f, indent=2, default=str)
        logger.error(
            f"HARD STOP at stage={stage}: {exc}. Full context written to {err_path}"
        )

    def _forward_batch(self, batch: dict) -> torch.Tensor:
        body = batch["body"].to(self.device, non_blocking=True)
        body_valid = batch["body_valid"].to(self.device, non_blocking=True)
        hands = batch["hands"].to(self.device, non_blocking=True)
        hands_valid = batch["hands_valid"].to(self.device, non_blocking=True)
        face = batch["face"].to(self.device, non_blocking=True)
        face_valid = batch["face_valid"].to(self.device, non_blocking=True)
        src_pad = batch["src_key_padding_mask"].to(self.device, non_blocking=True)
        target_ids = batch["target_ids"].to(self.device, non_blocking=True)
        target_pad = batch["target_key_padding_mask"].to(self.device, non_blocking=True)

        decoder_input = target_ids[:, :-1]
        decoder_target = target_ids[:, 1:]
        decoder_input_pad = target_pad[:, :-1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(
                body,
                body_valid,
                hands,
                hands_valid,
                face,
                face_valid,
                src_pad,
                decoder_input,
                decoder_input_pad,
            )
            loss = self.loss_fn(
                logits.reshape(-1, logits.shape[-1]), decoder_target.reshape(-1)
            )
        return loss

    def train_epoch(self) -> float:
        self.model.train()
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(self.epoch)
        total_loss = 0.0
        n_micro = 0
        self.optimizer.zero_grad(set_to_none=True)
        epoch_start = time.time()

        for micro_step, batch in enumerate(self.train_loader):
            try:
                loss = self._forward_batch(batch)
                loss_to_backprop = loss / self.config.grad_accum_steps
                loss_to_backprop.backward()
            except (
                torch.cuda.OutOfMemoryError
            ) as e:  # HARD STOP — never silently recover
                self._log_error("train_epoch/forward_backward", batch, e)
                raise HardStopError(f"CUDA OOM during training: {e}") from e
            except Exception as e:
                self._log_error("train_epoch/forward_backward", batch, e)
                raise

            total_loss += loss.item()
            n_micro += 1

            if (micro_step + 1) % self.config.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()  # once per OPTIMIZER step, not per micro-batch
                self.global_step += 1

                if self.global_step % self.config.log_every_n_steps == 0:
                    mem = _mem_snapshot(self.device)
                    elapsed = time.time() - epoch_start
                    logger.info(
                        f"epoch={self.epoch} step={self.global_step} "
                        f"loss={total_loss / n_micro:.4f} lr={self.scheduler.get_last_lr()[0]:.2e} "
                        f"ram={mem['ram_used_gb']:.1f}GB vram={mem.get('vram_allocated_gb', 0):.1f}GB "
                        f"elapsed={elapsed:.0f}s"
                    )

        return total_loss / max(n_micro, 1)

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_val_bleu4": self.best_val_bleu4,
            "architecture": {
                "vocab_size": self.model.vocab_size,
                "t5_model": T5_MODEL_NAME,
                "hidden_dim": self.model.hidden_dim,
                "pad_token_id": self.model.pad_token_id,
                "bos_token_id": self.model.bos_token_id,
                "eos_token_id": self.model.eos_token_id,
            },
            "tokenizer": {
                "vocab_size": self.tokenizer.vocab_size,
                "pad_token_id": self.tokenizer.pad_token_id,
                "bos_token_id": self.tokenizer.bos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "unk_token_id": self.tokenizer.unk_token_id,
            },
            "random_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            },
        }
        if extra:
            state.update(extra)
        tmp = path.with_suffix(".pt.partial")
        torch.save(state, tmp)
        tmp.replace(path)
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: Path, strict_architecture: bool = True) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        state = torch.load(path, map_location=self.device, weights_only=False)

        arch = state.get("architecture", {})
        if strict_architecture:
            if arch.get("vocab_size") != self.model.vocab_size:
                raise HardStopError(
                    f"Checkpoint vocab_size={arch.get('vocab_size')} != current model vocab_size="
                    f"{self.model.vocab_size}. Refusing to load an incompatible checkpoint."
                )
            if (
                arch.get("t5_model") != T5_MODEL_NAME
                or arch.get("hidden_dim") != self.model.hidden_dim
            ):
                raise HardStopError(
                    f"Checkpoint architecture {arch} does not match the current model."
                )

        tok = state.get("tokenizer", {})
        if (
            tok.get("pad_token_id") != self.tokenizer.pad_token_id
            or tok.get("eos_token_id") != self.tokenizer.eos_token_id
        ):
            raise HardStopError(
                f"Checkpoint tokenizer {tok} is incompatible with the current tokenizer."
            )

        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.epoch = state["epoch"]
        self.global_step = state["global_step"]
        self.best_val_bleu4 = state["best_val_bleu4"]

        rs = state.get("random_state")
        if rs:
            random.setstate(rs["python"])
            np.random.set_state(rs["numpy"])
            # torch.set_rng_state requires a CPU ByteTensor even when map_location moved
            # everything else in the checkpoint onto the training device.
            torch.set_rng_state(rs["torch"].cpu().to(torch.uint8))
            if rs.get("torch_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(
                    [t.cpu().to(torch.uint8) for t in rs["torch_cuda"]]
                )

        logger.info(
            f"Resumed from checkpoint {path}: epoch={self.epoch} global_step={self.global_step}"
        )
        return state
