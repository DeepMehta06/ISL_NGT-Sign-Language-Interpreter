"""Training loss: label-smoothed cross-entropy, ignoring the pad token."""

from __future__ import annotations

import torch.nn as nn

from backend.phase3.constants import LABEL_SMOOTHING


def build_translation_loss(pad_token_id: int) -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(
        ignore_index=pad_token_id, label_smoothing=LABEL_SMOOTHING
    )
