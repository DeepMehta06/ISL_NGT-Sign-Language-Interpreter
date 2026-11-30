"""Dynamic-padding collate function: pads each batch to its own longest sample.

Never pads to a global dataset-wide maximum (see docs/phases/PHASE_3.md,
RAM/VRAM strategy). Produces source padding masks (True = PAD, for the
Transformer encoder) and target padding masks (True = PAD, for the decoder).
"""

from __future__ import annotations

import torch


class Phase3Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        bsz = len(batch)
        src_lens = [b["src_length"] for b in batch]
        tgt_lens = [b["target_length"] for b in batch]
        t_max = max(src_lens)
        s_max = max(tgt_lens)

        body = torch.zeros(bsz, t_max, batch[0]["body"].shape[1], dtype=torch.float32)
        body_valid = torch.zeros(
            bsz, t_max, batch[0]["body_valid"].shape[1], dtype=torch.float32
        )
        hands = torch.zeros(bsz, t_max, batch[0]["hands"].shape[1], dtype=torch.float32)
        hands_valid = torch.zeros(
            bsz, t_max, batch[0]["hands_valid"].shape[1], dtype=torch.float32
        )
        face = torch.zeros(bsz, t_max, batch[0]["face"].shape[1], dtype=torch.float32)
        face_valid = torch.zeros(
            bsz, t_max, batch[0]["face_valid"].shape[1], dtype=torch.float32
        )
        src_key_padding_mask = torch.ones(bsz, t_max, dtype=torch.bool)  # True = PAD

        target_ids = torch.full((bsz, s_max), self.pad_token_id, dtype=torch.long)
        target_key_padding_mask = torch.ones(bsz, s_max, dtype=torch.bool)  # True = PAD

        uids = []
        for i, sample in enumerate(batch):
            t = sample["src_length"]
            s = sample["target_length"]
            body[i, :t] = sample["body"]
            body_valid[i, :t] = sample["body_valid"]
            hands[i, :t] = sample["hands"]
            hands_valid[i, :t] = sample["hands_valid"]
            face[i, :t] = sample["face"]
            face_valid[i, :t] = sample["face_valid"]
            src_key_padding_mask[i, :t] = False

            target_ids[i, :s] = sample["target_ids"]
            target_key_padding_mask[i, :s] = False
            uids.append(sample["uid"])

        return {
            "uid": uids,
            "body": body,
            "body_valid": body_valid,
            "hands": hands,
            "hands_valid": hands_valid,
            "face": face,
            "face_valid": face_valid,
            "src_key_padding_mask": src_key_padding_mask,
            "src_lengths": torch.tensor(src_lens, dtype=torch.long),
            "target_ids": target_ids,
            "target_key_padding_mask": target_key_padding_mask,
            "target_lengths": torch.tensor(tgt_lens, dtype=torch.long),
        }
