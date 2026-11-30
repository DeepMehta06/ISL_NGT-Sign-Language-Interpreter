import pandas as pd
import pytest

from backend.phase3.data.collator import Phase3Collator
from backend.phase3.data.isign_dataset import IsignDataset
from backend.phase3.data.tokenizer import Phase3Tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return Phase3Tokenizer()


@pytest.fixture
def manifest_csv(tmp_path, sample_pose_path):
    df = pd.DataFrame(
        {
            "uid": ["sample1", "sample2"],
            "text": ["hello world", "a much longer sentence for padding purposes"],
            "pose_path": [str(sample_pose_path), str(sample_pose_path)],
        }
    )
    path = tmp_path / "manifest_test.csv"
    df.to_csv(path, index=False)
    return path


def test_dataset_len(manifest_csv, tokenizer):
    ds = IsignDataset(manifest_csv, tokenizer)
    assert len(ds) == 2


def test_dataset_getitem_shapes(manifest_csv, tokenizer):
    ds = IsignDataset(manifest_csv, tokenizer)
    item = ds[0]
    assert item["body"].shape[1] == 198
    assert item["hands"].shape[1] == 126
    assert item["face"].shape[1] == 204
    assert item["body"].shape[0] == item["src_length"]
    assert item["target_ids"][0].item() == tokenizer.bos_token_id
    assert item["target_ids"][-1].item() == tokenizer.eos_token_id


def test_dataset_with_collator(manifest_csv, tokenizer):
    ds = IsignDataset(manifest_csv, tokenizer)
    collator = Phase3Collator(pad_token_id=tokenizer.pad_token_id)
    batch = collator([ds[0], ds[1]])
    assert batch["body"].shape[0] == 2
    assert batch["src_key_padding_mask"].shape[0] == 2
