"""Length-bucketed batch sampler.

Clips in a batch are padded to the longest one, so mixing a 20-frame clip with
a 500-frame clip wastes most of the batch on padding. Training shuffles into
large chunks, sorts each chunk by length, cuts it into batches, then shuffles
the batch order: batches are similar-length but the epoch stays random.
Evaluation uses one global length sort (deterministic).
"""

from __future__ import annotations

import random
from typing import Iterator, Sequence

from torch.utils.data import Sampler

DEFAULT_CHUNK_BATCHES = 50


class LengthBucketBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
        chunk_batches: int = DEFAULT_CHUNK_BATCHES,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.chunk_size = batch_size * chunk_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self.lengths)))
        if not self.shuffle:
            order.sort(key=self.lengths.__getitem__)
            for i in range(0, len(order), self.batch_size):
                yield order[i : i + self.batch_size]
            return

        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(order)
        batches: list[list[int]] = []
        for start in range(0, len(order), self.chunk_size):
            chunk = sorted(
                order[start : start + self.chunk_size], key=self.lengths.__getitem__
            )
            batches.extend(
                chunk[i : i + self.batch_size]
                for i in range(0, len(chunk), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches
