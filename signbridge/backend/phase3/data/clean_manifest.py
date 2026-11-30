"""Builds cleaned train/val/test manifests from the originals plus file_stats.csv.

Removes rows with empty target text, rows whose recording is unusable (too
few valid landmarks), and training clips longer than ``TRAIN_MAX_SRC_LENGTH``
downsampled frames. Clips are never cut: a row pairs one clip with one full
sentence and there are no word-level timestamps, so only whole clips are
dropped. Validation and test keep every clip that passes the quality
filters. The original manifests and all raw/extracted data are left
untouched; every removal is listed with its reason in ``removed_rows.csv``.
Splits are inherited from the original manifests, so removing rows cannot
introduce source-group leakage. ``clean_summary.json`` also reports how many
rows other candidate cutoffs would remove.

Run: ``python -m backend.phase3.data.clean_manifest``
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import pandas as pd

from backend.core.logger import get_logger
from backend.phase3.config import settings
from backend.phase3.constants import (
    BAD_RECORDING_MIN_VALID_FRAC,
    LENGTH_CUTOFF_CANDIDATES,
    TRAIN_MAX_SRC_LENGTH,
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
    removed_over_length_train: int = 0
    train_max_src_length: int = TRAIN_MAX_SRC_LENGTH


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
    too_long = (merged["split"] == "train") & (
        merged["downsampled_frames"] > TRAIN_MAX_SRC_LENGTH
    )
    quality_ok = ~(empty | bad)
    keep = quality_ok & ~too_long

    flags = pd.DataFrame(
        {"empty_text": empty, "bad_recording": bad, "over_length_cutoff": too_long}
    )
    removed = merged.loc[~keep, ["uid", "split"]].copy()
    removed["reason"] = flags.loc[~keep].apply(
        lambda row: "+".join(flags.columns[row.to_numpy()]), axis=1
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

    eligible_len = merged.loc[quality_ok, ["split", "downsampled_frames"]]
    quantiles = eligible_len["downsampled_frames"].quantile(list(_LENGTH_QUANTILES))
    length_quantiles = {f"p{q * 100:g}": float(v) for q, v in quantiles.items()}
    length_quantiles["max"] = float(eligible_len["downsampled_frames"].max())
    over_cutoff = {
        str(c): {
            split: int(
                (
                    (eligible_len["split"] == split)
                    & (eligible_len["downsampled_frames"] > c)
                ).sum()
            )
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
        removed_over_length_train=int((too_long & quality_ok).sum()),
    )
    summary_path.write_text(json.dumps(asdict(summary), indent=2))
    logger.info(f"Clean manifest built: {summary}")
    return summary


if __name__ == "__main__":
    build_clean_manifest()
