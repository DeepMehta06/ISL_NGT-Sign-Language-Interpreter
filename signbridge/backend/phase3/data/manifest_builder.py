"""Builds the iSign train/val/test manifest from the raw uid,text CSV.

Each CSV row is one independent (uid -> .pose file -> English text) sample —
no video reconstruction, no concatenation of sequential UIDs (see
docs/phases/PHASE_3.md). Splits are made at the *source group* level (the
UID prefix before its trailing ``-N``/``--N`` index) so that rows drawn from
the same source video/page never leak across train/val/test.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass

import pandas as pd

from backend.core.logger import get_logger
from backend.phase3.config import settings

logger = get_logger(__name__)

_UID_GROUP_RE = re.compile(r"^(.*?)-{1,2}(\d+)$")
_SPLIT_SEED = 42
_TRAIN_FRAC, _VAL_FRAC, _TEST_FRAC = 0.90, 0.05, 0.05


@dataclass
class ManifestSummary:
    total_rows: int
    rows_with_pose_file: int
    rows_missing_pose_file: int
    num_groups: int
    train_rows: int
    val_rows: int
    test_rows: int


def _uid_group(uid: str) -> str:
    m = _UID_GROUP_RE.match(uid)
    return m.group(1) if m else uid


def build_manifest(force: bool = False) -> ManifestSummary:
    """Read the raw CSV, verify pose files exist, split by group, write manifests."""
    settings.manifest_dir.mkdir(parents=True, exist_ok=True)
    summary_path = settings.manifest_dir / "summary.json"
    if summary_path.exists() and not force:
        with open(summary_path) as f:
            data = json.load(f)
        logger.info(
            f"Manifest already built, skipping (use force=True to rebuild): {data}"
        )
        return ManifestSummary(**data)

    df = pd.read_csv(settings.isign_csv)
    if list(df.columns) != ["uid", "text"]:
        raise ValueError(f"Unexpected iSign CSV columns: {df.columns.tolist()}")
    logger.info(f"Loaded iSign manifest CSV: {len(df)} rows")

    df["group"] = df["uid"].astype(str).map(_uid_group)
    df["pose_path"] = (
        df["uid"]
        .astype(str)
        .map(lambda u: str(settings.poses_extracted_dir / f"{u}.pose"))
    )
    df["pose_exists"] = df["pose_path"].map(lambda p: __import__("os").path.exists(p))

    missing = int((~df["pose_exists"]).sum())
    if missing:
        logger.warning(
            f"{missing}/{len(df)} rows have no extracted .pose file yet (excluded from manifest)"
        )
    df = df[df["pose_exists"]].reset_index(drop=True)

    groups = sorted(df["group"].unique().tolist())
    rng = random.Random(_SPLIT_SEED)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(n * _TRAIN_FRAC)
    n_val = int(n * _VAL_FRAC)
    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train : n_train + n_val])
    test_groups = set(groups[n_train + n_val :])

    def split_of(g: str) -> str:
        if g in train_groups:
            return "train"
        if g in val_groups:
            return "val"
        return "test"

    df["split"] = df["group"].map(split_of)

    for split in ("train", "val", "test"):
        out = df[df["split"] == split][["uid", "text", "pose_path"]]
        out.to_csv(settings.manifest_dir / f"manifest_{split}.csv", index=False)
        logger.info(f"Wrote manifest_{split}.csv: {len(out)} rows")

    summary = ManifestSummary(
        total_rows=int(len(df) + missing),
        rows_with_pose_file=int(len(df)),
        rows_missing_pose_file=missing,
        num_groups=n,
        train_rows=int((df["split"] == "train").sum()),
        val_rows=int((df["split"] == "val").sum()),
        test_rows=int((df["split"] == "test").sum()),
    )
    with open(summary_path, "w") as f:
        json.dump(asdict(summary), f, indent=2)
    logger.info(f"Manifest build complete: {summary}")
    return summary


if __name__ == "__main__":
    build_manifest()
