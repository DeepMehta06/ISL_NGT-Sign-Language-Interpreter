"""Lazy-loading PyTorch Dataset over the iSign manifest.

Each ``__getitem__`` opens exactly one ``.pose`` file from disk and runs it
through :class:`PosePreprocessor` on demand — the full pose corpus is never
preloaded into memory (see docs/phases/PHASE_3.md, RAM/VRAM strategy).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from pose_format import Pose
from torch.utils.data import Dataset

from backend.core.logger import get_logger
from backend.phase3.data.preprocessor import PosePreprocessor
from backend.phase3.data.tokenizer import LongTargetPolicy, Phase3Tokenizer

logger = get_logger(__name__)


class IsignDataset(Dataset):
    """One sample = one manifest row = one independent (.pose, text) pair."""

    def __init__(
        self,
        manifest_csv: str | Path,
        tokenizer: Phase3Tokenizer,
        long_target_policy: LongTargetPolicy = LongTargetPolicy.TRUNCATE,
    ):
        self.manifest_csv = Path(manifest_csv)
        self.df = pd.read_csv(self.manifest_csv)
        self.tokenizer = tokenizer
        self.long_target_policy = long_target_policy
        self.preprocessor = PosePreprocessor()
        logger.info(
            f"IsignDataset loaded {len(self.df)} rows from {self.manifest_csv.name}"
        )

    def __len__(self) -> int:
        return len(self.df)

    @property
    def lengths(self) -> list[int]:
        """Downsampled pose lengths, needed for length-bucketed batching."""
        if "src_length" not in self.df.columns:
            raise ValueError(
                f"{self.manifest_csv.name} has no src_length column; use a *_clean manifest"
            )
        return self.df["src_length"].astype(int).tolist()

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        pose_path = row["pose_path"]
        try:
            with open(pose_path, "rb") as f:
                pose = Pose.read(f.read())
        except Exception as e:
            raise RuntimeError(
                f"Failed to read pose file for uid={row['uid']!r} at {pose_path}: {e}"
            ) from e

        processed = self.preprocessor.process(pose)
        target = self.tokenizer.encode(str(row["text"]), policy=self.long_target_policy)

        return {
            "uid": str(row["uid"]),
            "body": torch.from_numpy(processed.body),
            "body_valid": torch.from_numpy(processed.body_valid),
            "hands": torch.from_numpy(processed.hands),
            "hands_valid": torch.from_numpy(processed.hands_valid),
            "face": torch.from_numpy(processed.face),
            "face_valid": torch.from_numpy(processed.face_valid),
            "src_length": processed.length,
            "target_ids": torch.tensor(target.input_ids, dtype=torch.long),
            "target_length": target.length,
            "target_was_truncated": target.was_truncated,
        }
