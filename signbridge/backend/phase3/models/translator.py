"""Phase 3 model: pose encoder stack -> adapter -> pretrained T5 -> vocab logits.

The pose stack (three modality encoders + fusion, 384-d per frame) is trained
from scratch. The adapter maps those frames into T5's embedding space and
they enter T5's encoder as ``inputs_embeds``; T5's own decoder then writes the
English text. Nothing in T5 is frozen: the trainer gives the pose side a
higher learning rate than T5 (see ``pose_parameters`` / ``t5_parameters``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import T5Config, T5ForConditionalGeneration

from backend.phase3.constants import DROPOUT, FUSION_DIM, T5_MODEL_NAME
from backend.phase3.models.pose_encoder import PoseEncoderStack


class PoseAdapter(nn.Module):
    """Linear projection into T5's hidden size, scaled to match T5's embeddings.

    T5 embeddings are far larger than unit-variance activations. The LayerNorm
    gain starts at the embedding std so the pose frames arrive on the same
    scale the pretrained encoder was trained on.
    """

    def __init__(self, hidden_dim: int, init_scale: float, dropout: float = DROPOUT):
        super().__init__()
        self.proj = nn.Linear(FUSION_DIM, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.constant_(self.norm.weight, init_scale)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.norm(self.proj(x)))


class Phase3Translator(nn.Module):
    def __init__(self, t5: T5ForConditionalGeneration):
        super().__init__()
        self.t5 = t5
        cfg = t5.config
        self.vocab_size = cfg.vocab_size
        self.pad_token_id = cfg.pad_token_id
        self.bos_token_id = cfg.decoder_start_token_id
        self.eos_token_id = cfg.eos_token_id
        self.hidden_dim = cfg.d_model

        self.pose_encoder_stack = PoseEncoderStack()
        embed_std = float(t5.get_input_embeddings().weight.detach().float().std())
        self.adapter = PoseAdapter(cfg.d_model, init_scale=embed_std)
        self._gradient_checkpointing = False

    @classmethod
    def from_pretrained(cls, name: str = T5_MODEL_NAME) -> "Phase3Translator":
        return cls(T5ForConditionalGeneration.from_pretrained(name))

    @classmethod
    def from_config(cls, config: T5Config) -> "Phase3Translator":
        return cls(T5ForConditionalGeneration(config))

    def pose_parameters(self):
        return [*self.pose_encoder_stack.parameters(), *self.adapter.parameters()]

    def t5_parameters(self):
        return list(self.t5.parameters())

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._gradient_checkpointing = enabled
        if enabled:
            self.t5.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            self.t5.gradient_checkpointing_disable()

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
        x = self.adapter(x)
        out = self.t5.encoder(
            inputs_embeds=x,
            attention_mask=(~src_key_padding_mask).long(),
            use_cache=False,
        )
        return out.last_hidden_state

    def decode(
        self,
        target_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        target_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.t5.decoder(
            input_ids=target_ids,
            attention_mask=(
                None
                if target_key_padding_mask is None
                else (~target_key_padding_mask).long()
            ),
            encoder_hidden_states=memory,
            encoder_attention_mask=(~memory_key_padding_mask).long(),
            use_cache=False,
        )
        hidden = out.last_hidden_state
        if self.t5.config.tie_word_embeddings:
            hidden = hidden * (self.hidden_dim**-0.5)
        return self.t5.lm_head(hidden)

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
