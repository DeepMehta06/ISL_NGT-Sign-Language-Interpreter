"""LR schedule: linear warmup to peak_lr over WARMUP_STEPS, then inverse-sqrt decay.

    step <= warmup_steps:  lr = peak_lr * step / warmup_steps
    step >  warmup_steps:  lr = peak_lr * sqrt(warmup_steps / step)

This is intentionally NOT the literal Vaswani et al. formula (which fixes the
peak LR as a function of d_model and warmup rather than letting it be set
independently) — this schedule takes an explicit peak_lr.
Parameter groups may carry an ``lr_scale`` (default 1.0) so different parts of
the model follow the same curve at different heights. ``step()`` must be called
once per *optimizer* update, not once per mini-batch, when gradient
accumulation is enabled.
"""

from __future__ import annotations

import math

from torch.optim import Optimizer

from backend.phase3.constants import POSE_PEAK_LR, WARMUP_STEPS


class WarmupInverseSqrtScheduler:
    def __init__(
        self,
        optimizer: Optimizer,
        peak_lr: float = POSE_PEAK_LR,
        warmup_steps: int = WARMUP_STEPS,
    ):
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self._apply_lr(self._compute_lr(0))

    def _compute_lr(self, step: int) -> float:
        if step == 0:
            return 0.0
        if step <= self.warmup_steps:
            return self.peak_lr * step / self.warmup_steps
        return self.peak_lr * math.sqrt(self.warmup_steps / step)

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)

    def step(self) -> float:
        """Advance one *optimizer* step. Returns the new LR."""
        self.step_num += 1
        lr = self._compute_lr(self.step_num)
        self._apply_lr(lr)
        return lr

    def get_last_lr(self) -> list[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "step_num": self.step_num,
            "peak_lr": self.peak_lr,
            "warmup_steps": self.warmup_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        self.step_num = state["step_num"]
        self.peak_lr = state.get("peak_lr", self.peak_lr)
        self.warmup_steps = state.get("warmup_steps", self.warmup_steps)
        self._apply_lr(self._compute_lr(self.step_num))
