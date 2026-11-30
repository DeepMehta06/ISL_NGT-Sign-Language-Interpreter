"""Mandatory pre-training model validation (spec section 21): synthetic-data
forward pass checks that must all pass before Stage 06 (smoke test) begins.
"""

import pytest
import torch

from backend.phase3.constants import BODY_INPUT_DIM, FACE_INPUT_DIM, HANDS_INPUT_DIM
from backend.phase3.models.translator import Phase3Translator, generate_causal_mask

VOCAB_SIZE = 300
PAD, BOS, EOS = 0, 1, 2


def make_model():
    return Phase3Translator(
        vocab_size=VOCAB_SIZE, pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS
    )


def make_batch(bsz=2, t=7, s=5, device="cpu"):
    body = torch.randn(bsz, t, BODY_INPUT_DIM, device=device)
    body_valid = torch.randint(
        0, 2, (bsz, t, BODY_INPUT_DIM // 3), device=device
    ).float()
    hands = torch.randn(bsz, t, HANDS_INPUT_DIM, device=device)
    hands_valid = torch.randint(
        0, 2, (bsz, t, HANDS_INPUT_DIM // 3), device=device
    ).float()
    face = torch.randn(bsz, t, FACE_INPUT_DIM, device=device)
    face_valid = torch.randint(
        0, 2, (bsz, t, FACE_INPUT_DIM // 3), device=device
    ).float()
    src_pad = torch.zeros(bsz, t, dtype=torch.bool, device=device)
    target_ids = torch.randint(3, VOCAB_SIZE, (bsz, s), device=device)
    target_pad = torch.zeros(bsz, s, dtype=torch.bool, device=device)
    return dict(
        body=body,
        body_valid=body_valid,
        hands=hands,
        hands_valid=hands_valid,
        face=face,
        face_valid=face_valid,
        src_pad=src_pad,
        target_ids=target_ids,
        target_pad=target_pad,
    )


def test_output_shape():
    model = make_model()
    b = make_batch()
    logits = model(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        b["target_ids"],
        b["target_pad"],
    )
    assert logits.shape == (2, 5, VOCAB_SIZE)


def test_no_nan_or_inf():
    model = make_model()
    b = make_batch()
    logits = model(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        b["target_ids"],
        b["target_pad"],
    )
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()


def test_causal_mask_blocks_future():
    mask = generate_causal_mask(5, torch.device("cpu"))
    assert torch.isinf(mask[0, 1])  # position 0 cannot see position 1
    assert mask[0, 0] == 0.0  # position 0 can see itself
    assert mask[4, 0] == 0.0  # position 4 can see position 0


def test_causal_mask_actually_used_in_decoder():
    """Changing a future target token must not change earlier logits."""
    model = make_model()
    model.eval()
    b = make_batch(bsz=1, t=6, s=4)
    memory = model.encode(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
    )
    logits_a = model.decode(b["target_ids"], memory, b["src_pad"])

    altered = b["target_ids"].clone()
    altered[0, -1] = (altered[0, -1] + 1) % VOCAB_SIZE
    logits_b = model.decode(altered, memory, b["src_pad"])

    torch.testing.assert_close(logits_a[:, :-1], logits_b[:, :-1])


def test_src_padding_mask_ignored_by_encoder():
    model = make_model()
    model.eval()
    b = make_batch(bsz=1, t=8)
    b["src_pad"][:, 5:] = True  # last 3 frames are padding

    memory_a = model.encode(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
    )

    b["body"][:, 5:] = torch.randn_like(b["body"][:, 5:]) * 100  # perturb padded region
    memory_b = model.encode(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
    )

    torch.testing.assert_close(memory_a[:, :5], memory_b[:, :5], atol=1e-4, rtol=1e-3)


def test_modality_dropout_active_in_training():
    import random

    model = make_model()
    model.train()
    torch.manual_seed(0)
    random.seed(0)  # ModalityDropout uses the stdlib random module, not torch's RNG
    b = make_batch(bsz=64, t=4)
    stack = model.pose_encoder_stack
    body_emb = stack.body_encoder(b["body"], b["body_valid"])
    hands_emb = stack.hands_encoder(b["hands"], b["hands_valid"])
    face_emb = stack.face_encoder(b["face"], b["face_valid"])
    body_out, hands_out, face_out = stack.modality_dropout(
        body_emb.clone(), hands_emb.clone(), face_emb.clone()
    )
    any_dropped = (
        (body_out.abs().sum(dim=(1, 2)) == 0).any()
        or (hands_out.abs().sum(dim=(1, 2)) == 0).any()
        or (face_out.abs().sum(dim=(1, 2)) == 0).any()
    )
    assert (
        any_dropped
    ), "with p=0.1 over 64 samples, expected at least one dropped modality"


def test_modality_dropout_never_drops_all_three():
    model = make_model()
    model.train()
    b = make_batch(bsz=200, t=3)
    stack = model.pose_encoder_stack
    body_emb = stack.body_encoder(b["body"], b["body_valid"])
    hands_emb = stack.hands_encoder(b["hands"], b["hands_valid"])
    face_emb = stack.face_encoder(b["face"], b["face_valid"])
    body_out, hands_out, face_out = stack.modality_dropout(
        body_emb, hands_emb, face_emb
    )
    all_zero = (
        (body_out.abs().sum(dim=(1, 2)) == 0)
        & (hands_out.abs().sum(dim=(1, 2)) == 0)
        & (face_out.abs().sum(dim=(1, 2)) == 0)
    )
    assert not all_zero.any()


def test_modality_dropout_noop_in_eval():
    model = make_model()
    model.eval()
    b = make_batch(bsz=10, t=3)
    stack = model.pose_encoder_stack
    body_emb = stack.body_encoder(b["body"], b["body_valid"])
    hands_emb = stack.hands_encoder(b["hands"], b["hands_valid"])
    face_emb = stack.face_encoder(b["face"], b["face_valid"])
    body_out, hands_out, face_out = stack.modality_dropout(
        body_emb.clone(), hands_emb.clone(), face_emb.clone()
    )
    torch.testing.assert_close(body_out, body_emb)
    torch.testing.assert_close(hands_out, hands_emb)
    torch.testing.assert_close(face_out, face_emb)


def test_parameter_count_positive():
    model = make_model()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0


def test_gradients_flow():
    model = make_model()
    model.train()
    b = make_batch()
    logits = model(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        b["target_ids"],
        b["target_pad"],
    )
    loss = logits.sum()
    loss.backward()
    grad_norms = [
        p.grad.norm().item() for p in model.parameters() if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_forward():
    model = make_model().cuda()
    b = make_batch(device="cuda")
    logits = model(
        b["body"],
        b["body_valid"],
        b["hands"],
        b["hands_valid"],
        b["face"],
        b["face_valid"],
        b["src_pad"],
        b["target_ids"],
        b["target_pad"],
    )
    assert logits.is_cuda
    assert not torch.isnan(logits).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp16_forward():
    model = make_model().cuda()
    b = make_batch(device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(
            b["body"],
            b["body_valid"],
            b["hands"],
            b["hands_valid"],
            b["face"],
            b["face_valid"],
            b["src_pad"],
            b["target_ids"],
            b["target_pad"],
        )
    assert not torch.isnan(logits.float()).any()
    assert not torch.isinf(logits.float()).any()


def test_resize_token_embeddings():
    model = make_model()
    old_vocab = model.vocab_size
    model.resize_token_embeddings(old_vocab + 5)
    assert model.token_embedding.num_embeddings == old_vocab + 5
    assert model.output_projection.out_features == old_vocab + 5
