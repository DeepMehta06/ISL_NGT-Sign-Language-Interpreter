"""Full Phase 3 model: pose encoder stack -> Transformer encoder-decoder -> vocab logits.

Encoder: 6 layers, decoder: 4 layers, d_model=256, nhead=8, dim_feedforward=1024,
dropout=0.1, activation=relu, norm_first=True (see docs/phases/PHASE_3.md).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint_util

from backend.phase3.constants import (
    ACTIVATION,
    D_MODEL,
    DECODER_LAYERS,
    DROPOUT,
    ENCODER_LAYERS,
    FFN_DIM,
    N_HEADS,
    NORM_FIRST,
)
from backend.phase3.models.pose_encoder import (
    PoseEncoderStack,
    SinusoidalPositionalEncoding,
)


def generate_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
    """Upper-triangular float mask: 0 where attend is allowed, -inf where masked."""
    return torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)


class Phase3Translator(nn.Module):
    def __init__(
        self, vocab_size: int, pad_token_id: int, bos_token_id: int, eos_token_id: int
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        self.pose_encoder_stack = PoseEncoderStack()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            activation=ACTIVATION,
            norm_first=NORM_FIRST,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=ENCODER_LAYERS)

        self.token_embedding = nn.Embedding(
            vocab_size, D_MODEL, padding_idx=pad_token_id
        )
        self.decoder_positional_encoding = SinusoidalPositionalEncoding()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            activation=ACTIVATION,
            norm_first=NORM_FIRST,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=DECODER_LAYERS)
        self.output_projection = nn.Linear(D_MODEL, vocab_size)
        self._gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Recompute encoder/decoder activations in the backward pass instead of storing them."""
        self._gradient_checkpointing = enabled

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Grow the token embedding + output projection after tokenizer special tokens are added."""
        old_embedding = self.token_embedding
        new_embedding = nn.Embedding(
            new_vocab_size, D_MODEL, padding_idx=self.pad_token_id
        )
        with torch.no_grad():
            n = min(old_embedding.num_embeddings, new_vocab_size)
            new_embedding.weight[:n] = old_embedding.weight[:n]
        self.token_embedding = new_embedding

        old_proj = self.output_projection
        new_proj = nn.Linear(D_MODEL, new_vocab_size)
        with torch.no_grad():
            n = min(old_proj.out_features, new_vocab_size)
            new_proj.weight[:n] = old_proj.weight[:n]
            new_proj.bias[:n] = old_proj.bias[:n]
        self.output_projection = new_proj
        self.vocab_size = new_vocab_size

    def encode(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.pose_encoder_stack(
            body, body_valid, hands, hands_valid, face, face_valid
        )
        if self._gradient_checkpointing and self.training:
            return checkpoint_util.checkpoint(
                lambda inp: self.encoder(
                    inp, src_key_padding_mask=src_key_padding_mask
                ),
                x,
                use_reentrant=False,
            )
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        target_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        target_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt_emb = self.token_embedding(target_ids)
        tgt_emb = self.decoder_positional_encoding(tgt_emb)
        causal_mask = generate_causal_mask(target_ids.shape[1], target_ids.device)
        if self._gradient_checkpointing and self.training:
            hidden = checkpoint_util.checkpoint(
                lambda t, m: self.decoder(
                    tgt=t,
                    memory=m,
                    tgt_mask=causal_mask,
                    tgt_key_padding_mask=target_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                ),
                tgt_emb,
                memory,
                use_reentrant=False,
            )
        else:
            hidden = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=target_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return self.output_projection(hidden)

    def forward(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        target_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced training forward. Returns logits (B, S, vocab_size)."""
        memory = self.encode(
            body, body_valid, hands, hands_valid, face, face_valid, src_key_padding_mask
        )
        return self.decode(
            decoder_input_ids, memory, src_key_padding_mask, target_key_padding_mask
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        body: torch.Tensor,
        body_valid: torch.Tensor,
        hands: torch.Tensor,
        hands_valid: torch.Tensor,
        face: torch.Tensor,
        face_valid: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        max_length: int,
    ) -> torch.Tensor:
        """Greedy decode (used by fast validation / smoke-test sanity checks)."""
        self.eval()
        memory = self.encode(
            body, body_valid, hands, hands_valid, face, face_valid, src_key_padding_mask
        )
        bsz = body.shape[0]
        device = body.device
        ids = torch.full((bsz, 1), self.bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        for _ in range(max_length - 1):
            logits = self.decode(ids, memory, src_key_padding_mask)
            next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_ids = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_ids, self.pad_token_id),
                next_ids,
            )
            ids = torch.cat([ids, next_ids], dim=1)
            finished = finished | (next_ids.squeeze(1) == self.eos_token_id)
            if finished.all():
                break
        return ids
