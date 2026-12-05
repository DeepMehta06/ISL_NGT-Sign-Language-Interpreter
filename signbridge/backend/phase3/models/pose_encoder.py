"""Modality encoders, modality dropout, fusion, and sinusoidal positional encoding.

Pipeline (see docs/phases/PHASE_3.md):
    body(198)+body_valid(66)  -> 128 \\
    hands(126)+hands_valid(42)-> 128  }-> modality dropout -> concat(384) -> 384->256
    face(204)+face_valid(68) -> 128 /
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn

from backend.phase3.constants import (
    BODY_INPUT_DIM,
    DROPOUT,
    FACE_INPUT_DIM,
    FUSION_DIM,
    HANDS_INPUT_DIM,
    MODALITY_DROPOUT_P,
    MODALITY_EMBED_DIM,
    MODALITY_NAMES,
)


class ModalityEncoder(nn.Module):
    """Projects a modality's (coords, validity) pair to a shared embedding.

    Coordinate and validity signals are combined by summing two independent
    linear projections (each learns its own subspace, then the residual sum
    lets the network weigh geometric evidence against detection confidence)
    before LayerNorm + Dropout.
    """

    def __init__(
        self,
        coord_dim: int,
        valid_dim: int,
        embed_dim: int = MODALITY_EMBED_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.coord_proj = nn.Linear(coord_dim, embed_dim)
        self.valid_proj = nn.Linear(valid_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, coords: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self.coord_proj(coords) + self.valid_proj(valid)
        x = self.norm(x)
        return self.dropout(x)


class ModalityDropout(nn.Module):
    """Training-only: with probability p, zero exactly one modality per sample.

    Never drops more than one modality and never drops all three. A no-op
    (all modalities active) during evaluation/inference.
    """

    def __init__(self, p: float = MODALITY_DROPOUT_P):
        super().__init__()
        self.p = p

    def forward(self, body: torch.Tensor, hands: torch.Tensor, face: torch.Tensor):
        if not self.training or self.p <= 0:
            return body, hands, face

        bsz = body.shape[0]
        # Multiplicative keep-mask (B, 3): 1.0 = keep, 0.0 = suppress. Built out-of-place
        # so the modality-dropout op stays autograd-safe (no in-place writes on graph tensors).
        keep = torch.ones(bsz, 3, device=body.device, dtype=body.dtype)
        for b in range(bsz):
            if random.random() < self.p:
                drop_idx = random.randrange(len(MODALITY_NAMES))
                keep[b, drop_idx] = 0.0

        body = body * keep[:, 0].view(bsz, 1, 1)
        hands = hands * keep[:, 1].view(bsz, 1, 1)
        face = face * keep[:, 2].view(bsz, 1, 1)
        return body, hands, face


class FusionLayer(nn.Module):
    """Concatenate the three 128-d modality embeddings and mix them (384 -> 384)."""

    def __init__(self, fusion_dim: int = FUSION_DIM, dropout: float = DROPOUT):
        super().__init__()
        self.proj = nn.Linear(fusion_dim, fusion_dim)
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, body: torch.Tensor, hands: torch.Tensor, face: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([body, hands, face], dim=-1)
        x = self.proj(x)
        x = self.norm(x)
        return self.dropout(x)


class PoseEncoderStack(nn.Module):
    """Full body/hands/face -> fused (B, T, FUSION_DIM) stack."""

    def __init__(self):
        super().__init__()
        self.body_encoder = ModalityEncoder(BODY_INPUT_DIM, BODY_INPUT_DIM // 3)
        self.hands_encoder = ModalityEncoder(HANDS_INPUT_DIM, HANDS_INPUT_DIM // 3)
        self.face_encoder = ModalityEncoder(FACE_INPUT_DIM, FACE_INPUT_DIM // 3)
        self.modality_dropout = ModalityDropout()
        self.fusion = FusionLayer()

    def forward(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
    ) -> torch.Tensor:
        body_emb = self.body_encoder(body, body_valid)
        hands_emb = self.hands_encoder(hands, hands_valid)
        face_emb = self.face_encoder(face, face_valid)
        body_emb, hands_emb, face_emb = self.modality_dropout(
            body_emb, hands_emb, face_emb
        )
        return self.fusion(body_emb, hands_emb, face_emb)
