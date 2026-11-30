import pytest
import torch

from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.models.translator import Phase3Translator
from backend.phase3.training.trainer import HardStopError, Trainer, TrainerConfig


def _make_trainer(tmp_path, device):
    model = Phase3Translator(
        vocab_size=300, pad_token_id=0, bos_token_id=1, eos_token_id=2
    )

    class FakeTokenizer:
        vocab_size = 300
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 3

    return Trainer(
        model=model,
        tokenizer=FakeTokenizer(),
        train_loader=None,
        val_loader=None,
        run_dir=tmp_path,
        config=TrainerConfig(max_epochs=1),
        device=device,
    )


def test_trainer_hard_stops_without_cuda(tmp_path):
    with pytest.raises(HardStopError):
        _make_trainer(tmp_path, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_save_load_roundtrip(tmp_path):
    trainer = _make_trainer(tmp_path, device="cuda")
    trainer.epoch = 3
    trainer.global_step = 42
    trainer.best_val_bleu4 = 0.5

    ckpt_path = tmp_path / "checkpoints" / "test.pt"
    trainer.save_checkpoint(ckpt_path)
    assert ckpt_path.exists()

    trainer2 = _make_trainer(tmp_path, device="cuda")
    trainer2.load_checkpoint(ckpt_path)
    assert trainer2.epoch == 3
    assert trainer2.global_step == 42
    assert trainer2.best_val_bleu4 == 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_rejects_incompatible_vocab(tmp_path):
    trainer = _make_trainer(tmp_path, device="cuda")
    ckpt_path = tmp_path / "checkpoints" / "test.pt"
    trainer.save_checkpoint(ckpt_path)

    other_model = Phase3Translator(
        vocab_size=999, pad_token_id=0, bos_token_id=1, eos_token_id=2
    )

    class FakeTokenizer:
        vocab_size = 999
        pad_token_id = 0
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 3

    trainer2 = Trainer(
        model=other_model,
        tokenizer=FakeTokenizer(),
        train_loader=None,
        val_loader=None,
        run_dir=tmp_path,
        config=TrainerConfig(max_epochs=1),
        device="cuda",
    )
    with pytest.raises(HardStopError):
        trainer2.load_checkpoint(ckpt_path)
