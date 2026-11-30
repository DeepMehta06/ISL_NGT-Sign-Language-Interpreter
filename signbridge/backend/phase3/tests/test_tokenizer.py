import pytest

from backend.phase3.data.tokenizer import LongTargetPolicy, Phase3Tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return Phase3Tokenizer()


def test_special_tokens_resolved_dynamically(tokenizer):
    assert tokenizer.pad_token_id is not None
    assert tokenizer.bos_token_id is not None
    assert tokenizer.eos_token_id is not None
    assert tokenizer.unk_token_id is not None


def test_vocab_size_matches_tokenizer_len(tokenizer):
    assert tokenizer.vocab_size == len(tokenizer.tokenizer)


def test_encode_wraps_bos_eos(tokenizer):
    enc = tokenizer.encode("hello world")
    assert enc.input_ids[0] == tokenizer.bos_token_id
    assert enc.input_ids[-1] == tokenizer.eos_token_id
    assert not enc.was_truncated
    assert not enc.dropped


def test_decode_roundtrip(tokenizer):
    text = "the quick brown fox"
    enc = tokenizer.encode(text)
    decoded = tokenizer.decode(enc.input_ids)
    assert decoded.strip() == text


def test_truncation_policy_logs_and_truncates(tokenizer):
    long_text = " ".join(["word"] * 200)
    enc = tokenizer.encode(long_text, max_length=10, policy=LongTargetPolicy.TRUNCATE)
    assert enc.length == 10
    assert enc.was_truncated
    assert enc.input_ids[-1] == tokenizer.eos_token_id


def test_drop_policy(tokenizer):
    long_text = " ".join(["word"] * 200)
    enc = tokenizer.encode(long_text, max_length=10, policy=LongTargetPolicy.DROP)
    assert enc.dropped
    assert enc.input_ids == []


def test_error_policy_raises(tokenizer):
    long_text = " ".join(["word"] * 200)
    with pytest.raises(ValueError):
        tokenizer.encode(long_text, max_length=10, policy=LongTargetPolicy.ERROR)


def test_short_text_not_truncated(tokenizer):
    enc = tokenizer.encode("hi", max_length=64)
    assert not enc.was_truncated
    assert not enc.dropped
