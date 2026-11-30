import torch

from backend.phase3.data.collator import Phase3Collator

PAD_ID = 7


def make_sample(t, s, body_dim=198, valid_dim=66):
    return {
        "uid": f"u{t}_{s}",
        "body": torch.randn(t, body_dim),
        "body_valid": torch.ones(t, valid_dim),
        "hands": torch.randn(t, 126),
        "hands_valid": torch.ones(t, 42),
        "face": torch.randn(t, 204),
        "face_valid": torch.ones(t, 68),
        "src_length": t,
        "target_ids": torch.arange(s) + 1,
        "target_length": s,
    }


def test_pads_to_batch_max_not_global_max():
    batch = [make_sample(5, 3), make_sample(9, 6)]
    out = Phase3Collator(pad_token_id=PAD_ID)(batch)
    assert out["body"].shape == (2, 9, 198)
    assert out["target_ids"].shape == (2, 6)


def test_src_padding_mask_correct():
    batch = [make_sample(5, 3), make_sample(9, 6)]
    out = Phase3Collator(pad_token_id=PAD_ID)(batch)
    mask = out["src_key_padding_mask"]
    assert mask[0, :5].eq(False).all()
    assert mask[0, 5:].eq(True).all()
    assert mask[1].eq(False).all()


def test_target_padding_uses_pad_token_id():
    batch = [make_sample(5, 3), make_sample(5, 6)]
    out = Phase3Collator(pad_token_id=PAD_ID)(batch)
    assert (out["target_ids"][0, 3:] == PAD_ID).all()
    assert out["target_key_padding_mask"][0, :3].eq(False).all()
    assert out["target_key_padding_mask"][0, 3:].eq(True).all()


def test_single_sample_batch():
    batch = [make_sample(4, 2)]
    out = Phase3Collator(pad_token_id=PAD_ID)(batch)
    assert out["body"].shape == (1, 4, 198)
    assert out["src_key_padding_mask"].eq(False).all()
