import math

import pytest
import torch

from backend.phase3.training.scheduler import WarmupInverseSqrtScheduler


def _approx(x):
    return pytest.approx(x, rel=1e-6)


def make_optimizer():
    param = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.AdamW([param], lr=1.0)


def test_linear_warmup():
    opt = make_optimizer()
    sched = WarmupInverseSqrtScheduler(opt, peak_lr=1e-4, warmup_steps=4000)
    for _ in range(2000):
        lr = sched.step()
    assert lr == _approx(1e-4 * 2000 / 4000)


def test_peak_at_warmup_end():
    opt = make_optimizer()
    sched = WarmupInverseSqrtScheduler(opt, peak_lr=1e-4, warmup_steps=4000)
    for _ in range(4000):
        lr = sched.step()
    assert lr == _approx(1e-4)


def test_inverse_sqrt_decay_after_warmup():
    opt = make_optimizer()
    sched = WarmupInverseSqrtScheduler(opt, peak_lr=1e-4, warmup_steps=4000)
    for _ in range(8000):
        lr = sched.step()
    expected = 1e-4 * math.sqrt(4000 / 8000)
    assert lr == _approx(expected)


def test_step_once_per_optimizer_update_not_microbatch():
    """Simulates grad_accum=4: scheduler.step() called once per 4 micro-batches."""
    opt = make_optimizer()
    sched = WarmupInverseSqrtScheduler(opt, peak_lr=1e-4, warmup_steps=4000)
    grad_accum = 4
    n_microbatches = 4000  # 1000 optimizer steps
    for micro in range(n_microbatches):
        if (micro + 1) % grad_accum == 0:
            sched.step()
    assert sched.step_num == n_microbatches // grad_accum


def test_state_dict_roundtrip():
    opt = make_optimizer()
    sched = WarmupInverseSqrtScheduler(opt, peak_lr=1e-4, warmup_steps=4000)
    for _ in range(123):
        sched.step()
    state = sched.state_dict()

    opt2 = make_optimizer()
    sched2 = WarmupInverseSqrtScheduler(opt2, peak_lr=1e-4, warmup_steps=4000)
    sched2.load_state_dict(state)
    assert sched2.step_num == 123
    assert sched2.get_last_lr() == sched.get_last_lr()
