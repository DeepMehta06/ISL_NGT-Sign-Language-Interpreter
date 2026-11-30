import math

import pytest
import torch

from backend.phase3.models.pose_encoder import SinusoidalPositionalEncoding


def test_differs_by_position():
    pe = SinusoidalPositionalEncoding(d_model=16, initial_max_len=32)
    assert not torch.allclose(pe.pe[0], pe.pe[1])
    assert not torch.allclose(pe.pe[5], pe.pe[10])


def test_deterministic():
    pe1 = SinusoidalPositionalEncoding(d_model=16, initial_max_len=32)
    pe2 = SinusoidalPositionalEncoding(d_model=16, initial_max_len=32)
    torch.testing.assert_close(pe1.pe, pe2.pe)


def test_forward_adds_encoding():
    pe = SinusoidalPositionalEncoding(d_model=8, initial_max_len=16)
    x = torch.zeros(2, 5, 8)
    out = pe(x)
    torch.testing.assert_close(out[0], pe.pe[:5])


def test_dynamic_extension_not_truncated():
    pe = SinusoidalPositionalEncoding(d_model=8, initial_max_len=4)
    x = torch.zeros(1, 10, 8)
    out = pe(x)
    assert out.shape == (1, 10, 8)
    assert pe.pe.shape[0] >= 10


def test_first_few_values_match_formula():
    d_model = 4
    pe = SinusoidalPositionalEncoding(d_model=d_model, initial_max_len=8)
    pos = 3
    div_term = math.exp(0 * (-math.log(10000.0) / d_model))
    expected_sin = math.sin(pos * div_term)
    expected_cos = math.cos(pos * div_term)
    assert pe.pe[pos, 0].item() == pytest.approx(expected_sin, abs=1e-5)
    assert pe.pe[pos, 1].item() == pytest.approx(expected_cos, abs=1e-5)
