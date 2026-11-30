"""GPT2TokenizerFast wrapper for Phase 3 English target text.

Special-token IDs are never hardcoded: they are read dynamically off the
tokenizer after any missing special tokens (pad/bos/unk — GPT-2 ships with
only an eos token) are added. Callers must resize their model's token
embedding matrix to ``len(tokenizer)`` after construction, since special
tokens may have been added.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from transformers import GPT2TokenizerFast

from backend.core.logger import get_logger
from backend.phase3.constants import MAX_TARGET_TOKENS, TOKENIZER_NAME

logger = get_logger(__name__)


class LongTargetPolicy(str, Enum):
    """Explicit, configurable policy for targets exceeding MAX_TARGET_TOKENS."""

    TRUNCATE = "truncate"  # keep first MAX_TARGET_TOKENS-1 tokens + EOS, log it
    DROP = "drop"  # caller should exclude the sample; encode() flags it via `dropped`
    ERROR = "error"  # raise


@dataclass
class EncodedTarget:
    input_ids: list[int]
    length: int
    was_truncated: bool
    dropped: bool


class Phase3Tokenizer:
    """Wraps GPT2TokenizerFast with dynamically-resolved special tokens."""

    def __init__(self, name: str = TOKENIZER_NAME):
        tok = GPT2TokenizerFast.from_pretrained(name)
        to_add: dict[str, str] = {}
        if tok.pad_token is None:
            to_add["pad_token"] = "<pad>"
        if tok.bos_token is None:
            to_add["bos_token"] = "<bos>"
        if tok.eos_token is None:
            to_add["eos_token"] = "<eos>"
        if tok.unk_token is None:
            to_add["unk_token"] = "<unk>"

        self.num_added_tokens = 0
        if to_add:
            self.num_added_tokens = tok.add_special_tokens(to_add)
            logger.info(
                f"Added special tokens to GPT2TokenizerFast: {to_add} (embedding resize required)"
            )

        self.tokenizer = tok
        # Dynamically resolved — never hardcode these elsewhere.
        self.pad_token_id: int = tok.pad_token_id
        self.bos_token_id: int = tok.bos_token_id
        self.eos_token_id: int = tok.eos_token_id
        self.unk_token_id: int = (
            tok.unk_token_id if tok.unk_token_id is not None else tok.eos_token_id
        )
        self.vocab_size: int = len(tok)

        logger.info(
            f"Phase3Tokenizer ready: vocab_size={self.vocab_size} "
            f"pad={self.pad_token_id} bos={self.bos_token_id} eos={self.eos_token_id} unk={self.unk_token_id}"
        )

    def encode(
        self,
        text: str,
        max_length: int = MAX_TARGET_TOKENS,
        policy: LongTargetPolicy = LongTargetPolicy.TRUNCATE,
    ) -> EncodedTarget:
        """Encode English text to [BOS] + BPE tokens + [EOS], applying `policy` if >max_length."""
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
