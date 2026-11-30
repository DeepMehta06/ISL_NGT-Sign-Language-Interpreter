import torch

from backend.phase3.evaluation.beam_search import beam_search_generate
from backend.phase3.tests.test_model_forward import (
    BOS,
    EOS,
    PAD,
    VOCAB_SIZE,
    make_batch,
    make_model,
)


def test_beam_search_returns_one_sequence_per_sample():
    model = make_model()
    b = make_batch(bsz=3, t=6)
    results = beam_search_generate(
        model,
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        beam_size=2,
        max_length=8,
    )
    assert len(results) == 3


def test_beam_search_starts_with_bos():
    model = make_model()
    b = make_batch(bsz=2, t=5)
    results = beam_search_generate(
        model,
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        beam_size=3,
        max_length=10,
    )
    for seq in results:
        assert seq[0] == BOS


def test_beam_search_respects_max_length():
    model = make_model()
    b = make_batch(bsz=2, t=5)
    max_len = 6
    results = beam_search_generate(
        model,
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        beam_size=2,
        max_length=max_len,
    )
    for seq in results:
        assert len(seq) <= max_len


def test_beam_search_truncates_at_eos():
    model = make_model()
    b = make_batch(bsz=2, t=5)
    results = beam_search_generate(
        model,
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        beam_size=2,
        max_length=12,
    )
    for seq in results:
        if EOS in seq:
            assert seq[-1] == EOS
            assert seq.count(EOS) == 1
