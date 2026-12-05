import random

import pytest

from backend.phase3.data.batch_sampler import LengthBucketBatchSampler


@pytest.fixture
def lengths():
    rng = random.Random(0)
    return [rng.randint(10, 500) for _ in range(1000)]


def test_every_index_appears_exactly_once(lengths):
    sampler = LengthBucketBatchSampler(lengths, batch_size=8, shuffle=True)
    flat = [i for batch in sampler for i in batch]
    assert sorted(flat) == list(range(len(lengths)))


def test_len_matches_number_of_batches(lengths):
    sampler = LengthBucketBatchSampler(lengths, batch_size=8, shuffle=True)
    assert len(sampler) == len(list(sampler)) == 125


def test_last_partial_batch_is_kept():
    sampler = LengthBucketBatchSampler([5] * 10, batch_size=4, shuffle=False)
    assert [len(b) for b in sampler] == [4, 4, 2]


def test_training_batches_are_far_tighter_than_random(lengths):
    def mean_spread(batches):
        return sum(
            max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches
        ) / len(batches)

    bucketed = list(LengthBucketBatchSampler(lengths, 8, shuffle=True))
    rng = random.Random(1)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    random_batches = [order[i : i + 8] for i in range(0, len(order), 8)]
    assert mean_spread(bucketed) < 0.25 * mean_spread(random_batches)


def test_batch_order_is_shuffled_not_length_sorted(lengths):
    batch_max = [
        max(lengths[i] for i in b)
        for b in LengthBucketBatchSampler(lengths, 8, shuffle=True)
    ]
    assert batch_max != sorted(batch_max)


def test_epoch_changes_order_and_same_epoch_repeats(lengths):
    sampler = LengthBucketBatchSampler(lengths, 8, shuffle=True)
    sampler.set_epoch(0)
    first, again = list(sampler), list(sampler)
    sampler.set_epoch(1)
    assert first == again
    assert first != list(sampler)


def test_eval_mode_is_deterministic_and_globally_sorted(lengths):
    sampler = LengthBucketBatchSampler(lengths, 8, shuffle=False)
    flat_lengths = [lengths[i] for b in sampler for i in b]
    assert flat_lengths == sorted(lengths)
    assert list(sampler) == list(sampler)


def test_invalid_batch_size_rejected():
    with pytest.raises(ValueError):
        LengthBucketBatchSampler([1, 2], batch_size=0, shuffle=False)
