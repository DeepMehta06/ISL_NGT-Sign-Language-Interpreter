"""T5 tokenizer wrapper for Phase 3 English target text.

T5 has no BOS token: the decoder starts from the pad token (id 0) and a
sequence ends with EOS (id 1). Targets are encoded as ``[start] tokens [EOS]``
so ``target[:, :-1]`` is the decoder input and ``target[:, 1:]`` the label.
All ids are read off the tokenizer, never hardcoded. ``vocab_size`` is the
tokenizer length; the T5 embedding matrix is larger (padded), which is fine
because the model's ``vocab_size`` is what sizes the logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from transformers import T5TokenizerFast

from backend.core.logger import get_logger
from backend.phase3.constants import MAX_TARGET_TOKENS, T5_MODEL_NAME

logger = get_logger(__name__)


class LongTargetPolicy(str, Enum):
    TRUNCATE = "truncate"
    DROP = "drop"
    ERROR = "error"


@dataclass
class EncodedTarget:
    input_ids: list[int]
    length: int
    was_truncated: bool
    dropped: bool


class Phase3Tokenizer:
    def __init__(self, name: str = T5_MODEL_NAME):
        tok = T5TokenizerFast.from_pretrained(name)
        self.tokenizer = tok
        self.pad_token_id: int = tok.pad_token_id
        self.bos_token_id: int = tok.pad_token_id
        self.eos_token_id: int = tok.eos_token_id
        self.unk_token_id: int = tok.unk_token_id
        self.vocab_size: int = len(tok)
        self.num_added_tokens = 0
        logger.info(
            f"Phase3Tokenizer ready: vocab_size={self.vocab_size} "
            f"start/pad={self.pad_token_id} eos={self.eos_token_id} unk={self.unk_token_id}"
        )

    def encode(
        self,
        text: str,
        max_length: int = MAX_TARGET_TOKENS,
        policy: LongTargetPolicy = LongTargetPolicy.TRUNCATE,
    ) -> EncodedTarget:
        body_ids = self.tokenizer.encode(text, add_special_tokens=False)
        ids = [self.bos_token_id, *body_ids, self.eos_token_id]

        if len(ids) <= max_length:
            return EncodedTarget(
                input_ids=ids, length=len(ids), was_truncated=False, dropped=False
            )

        if policy == LongTargetPolicy.ERROR:
            raise ValueError(
                f"Target exceeds max_length={max_length} ({len(ids)} tokens): {text!r}"
            )
        if policy == LongTargetPolicy.DROP:
            logger.warning(
                f"Dropping target exceeding max_length={max_length} ({len(ids)} tokens): {text!r}"
            )
            return EncodedTarget(
                input_ids=[], length=0, was_truncated=False, dropped=True
            )

        truncated = ids[: max_length - 1] + [self.eos_token_id]
        logger.warning(
            f"Truncated target from {len(ids)} to {len(truncated)} tokens (max_length={max_length}): {text!r}"
        )
        return EncodedTarget(
            input_ids=truncated,
            length=len(truncated),
            was_truncated=True,
            dropped=False,
        )

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def __len__(self) -> int:
        return self.vocab_size
