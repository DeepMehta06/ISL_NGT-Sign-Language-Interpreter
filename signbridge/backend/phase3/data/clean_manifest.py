"""Builds cleaned train/val/test manifests from the originals plus file_stats.csv.

Removes rows with empty target text and rows whose recording is unusable
(too few valid landmarks). The original manifests and all raw/extracted data
are left untouched; every removal is listed with its reason in
``removed_rows.csv``. Splits are inherited from the original manifests, so
removing rows cannot introduce source-group leakage. No length cutoff is
applied here; ``clean_summary.json`` reports how many rows each candidate
cutoff would remove so the cutoff can be chosen from real numbers.

Run: ``python -m backend.phase3.data.clean_manifest``
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from backend.core.logger import get_logger
from backend.phase3.config import settings
from backend.phase3.constants import (
    BAD_RECORDING_MIN_VALID_FRAC,
    LENGTH_CUTOFF_CANDIDATES,
)
from backend.phase3.data.pose_stats import stats_path

logger = get_logger(__name__)

SPLITS = ("train", "val", "test")
SUMMARY_FILENAME = "clean_summary.json"
REMOVED_FILENAME = "removed_rows.csv"
_LENGTH_QUANTILES = (0.5, 0.95, 0.99, 0.999)


@dataclass
class CleanSummary:
    rows_in: int
    rows_out: int
    removed_empty_text: int
    removed_bad_recording: int
    removed_both: int
    bad_recording_rule_all_valid_frac: int
    bad_recording_rule_all_nonzero_frac: int
    per_split: dict[str, dict[str, int]]
    downsampled_length_quantiles: dict[str, float]
    rows_over_length_cutoff: dict[str, dict[str, int]]


def build_clean_manifest(force: bool = False) -> CleanSummary:
    """Write ``manifest_{split}_clean.csv`` and the removal/summary reports."""
    out_dir = settings.manifest_dir
    summary_path = out_dir / SUMMARY_FILENAME
    if summary_path.exists() and not force:
        logger.info(f"Clean manifest already built, skipping: {summary_path}")
        return CleanSummary(**json.loads(summary_path.read_text()))

    stats = pd.read_csv(stats_path())
    frames = []
    for split in SPLITS:
        df = pd.read_csv(out_dir / f"manifest_{split}.csv")
        df["split"] = split
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    merged = full.merge(stats, on="uid", how="left", validate="one_to_one")

    unscanned = int(merged["downsampled_frames"].isna().sum())
    if unscanned:
        raise ValueError(
            f"{unscanned} manifest rows have no entry in {stats_path()}; "
            "run backend.phase3.data.pose_stats to completion first"
        )

    empty = merged["text"].isna() | merged["text"].astype(str).str.strip().eq("")
    bad = merged["all_valid_frac"] < BAD_RECORDING_MIN_VALID_FRAC
    keep = ~(empty | bad)

    removed = merged.loc[~keep, ["uid", "split"]].copy()
    removed["reason"] = np.where(
        empty[~keep] & bad[~keep],
        "empty_text+bad_recording",
        np.where(empty[~keep], "empty_text", "bad_recording"),
    )
    removed.to_csv(out_dir / REMOVED_FILENAME, index=False)

    kept = merged[keep].copy()
    kept["src_length"] = kept["downsampled_frames"].astype(int)
    per_split: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        sub = kept[kept["split"] == split]
        sub[["uid", "text", "pose_path", "src_length"]].to_csv(
            out_dir / f"manifest_{split}_clean.csv", index=False
        )
        per_split[split] = {
            "rows_in": int((merged["split"] == split).sum()),
            "rows_out": int(len(sub)),
        }

    quantiles = kept["src_length"].quantile(list(_LENGTH_QUANTILES))
    length_quantiles = {f"p{q * 100:g}": float(v) for q, v in quantiles.items()}
    length_quantiles["max"] = float(kept["src_length"].max())
    over_cutoff = {
        str(c): {
            split: int(((kept["split"] == split) & (kept["src_length"] > c)).sum())
            for split in SPLITS
        }
        for c in LENGTH_CUTOFF_CANDIDATES
    }

    summary = CleanSummary(
        rows_in=int(len(merged)),
        rows_out=int(len(kept)),
        removed_empty_text=int((empty & ~bad).sum()),
        removed_bad_recording=int((bad & ~empty).sum()),
        removed_both=int((empty & bad).sum()),
        bad_recording_rule_all_valid_frac=int(bad.sum()),
        bad_recording_rule_all_nonzero_frac=int(
            (merged["all_nonzero_frac"] < BAD_RECORDING_MIN_VALID_FRAC).sum()
        ),
        per_split=per_split,
        downsampled_length_quantiles=length_quantiles,
        rows_over_length_cutoff=over_cutoff,
    )
    summary_path.write_text(json.dumps(asdict(summary), indent=2))
    logger.info(f"Clean manifest built: {summary}")
    return summary


if __name__ == "__main__":
    build_clean_manifest()
