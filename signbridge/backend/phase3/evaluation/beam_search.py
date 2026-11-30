"""Beam-search decoding for Phase3Translator (beam_size=4, length_penalty=1.0, max_length=64)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from backend.phase3.constants import BEAM_SIZE, LENGTH_PENALTY, MAX_GENERATION_LENGTH
from backend.phase3.models.translator import Phase3Translator


@torch.no_grad()
def beam_search_generate(
    model: Phase3Translator,
    body: torch.Tensor,
    body_valid: torch.Tensor,
    hands: torch.Tensor,
    hands_valid: torch.Tensor,
    face: torch.Tensor,
    face_valid: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    beam_size: int = BEAM_SIZE,
    max_length: int = MAX_GENERATION_LENGTH,
    length_penalty: float = LENGTH_PENALTY,
) -> list[list[int]]:
    """Batched beam search. Returns, per input sample, the best token-id sequence (no BOS/EOS stripped)."""
    model.eval()
    device = body.device
    bsz = body.shape[0]

    memory = model.encode(
        body, body_valid, hands, hands_valid, face, face_valid, src_key_padding_mask
    )
    d_model = memory.shape[-1]

    # Expand batch to (B * beam_size, ...)
    memory = (
        memory.unsqueeze(1)
        .expand(bsz, beam_size, -1, d_model)
        .reshape(bsz * beam_size, -1, d_model)
    )
    mem_pad = (
        src_key_padding_mask.unsqueeze(1)
        .expand(bsz, beam_size, -1)
        .reshape(bsz * beam_size, -1)
    )

    beam_ids = torch.full(
        (bsz * beam_size, 1), model.bos_token_id, dtype=torch.long, device=device
    )
    beam_scores = torch.full((bsz, beam_size), float("-inf"), device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.view(-1)  # (B*beam,)
    finished = torch.zeros(bsz * beam_size, dtype=torch.bool, device=device)

    for step in range(max_length - 1):
        logits = model.decode(beam_ids, memory, mem_pad)  # (B*beam, t, vocab)
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # (B*beam, vocab)
        vocab_size = log_probs.shape[-1]

        # Finished beams can only extend with PAD, at zero additional cost.
        log_probs = log_probs.masked_fill(finished.unsqueeze(1), float("-inf"))
        log_probs[finished, model.pad_token_id] = 0.0

        candidate_scores = beam_scores.unsqueeze(1) + log_probs  # (B*beam, vocab)
        candidate_scores = candidate_scores.view(bsz, beam_size * vocab_size)

        top_scores, top_idx = candidate_scores.topk(beam_size, dim=-1)  # (B, beam)
        beam_idx = torch.div(
            top_idx, vocab_size, rounding_mode="floor"
        )  # which source beam
        token_idx = top_idx % vocab_size  # which token

        batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)
        flat_beam_idx = (beam_idx + batch_offsets).view(-1)

        beam_ids = beam_ids[flat_beam_idx]
        beam_ids = torch.cat([beam_ids, token_idx.view(-1, 1)], dim=1)
        beam_scores = top_scores.view(-1)
        finished = finished[flat_beam_idx] | (token_idx.view(-1) == model.eos_token_id)
        memory = memory[flat_beam_idx]
        mem_pad = mem_pad[flat_beam_idx]

        if finished.all():
            break

    lengths = (beam_ids != model.pad_token_id).sum(dim=1).clamp(min=1).float()
    normalized = beam_scores / (lengths**length_penalty)
    normalized = normalized.view(bsz, beam_size)
    best_in_beam = normalized.argmax(dim=-1)

    beam_ids = beam_ids.view(bsz, beam_size, -1)
    results: list[list[int]] = []
    for b in range(bsz):
        seq = beam_ids[b, best_in_beam[b]].tolist()
        if model.eos_token_id in seq:
            seq = seq[: seq.index(model.eos_token_id) + 1]
        results.append(seq)
    return results
