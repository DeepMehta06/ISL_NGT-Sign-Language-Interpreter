"""One-pass per-file statistics scan over every .pose file in the manifests.

Records source/resampled/downsampled frame counts and landmark validity
(overall and per modality) into ``file_stats.csv`` next to the manifests.
Read-only with respect to the dataset. Resumable: uids already present in
``file_stats.csv`` are skipped, so an interrupted scan continues where it
stopped. Any unreadable file aborts the scan with the offending uid.

Run: ``python -m backend.phase3.data.pose_stats``
"""

from __future__ import annotations

import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pose_format import Pose

from backend.core.logger import get_logger
from backend.phase3.config import settings
from backend.phase3.constants import (
    CONFIDENCE_THRESHOLD,
    FACE_INDICES_FLAT,
    TARGET_FPS,
    TEMPORAL_DOWNSAMPLE_FACTOR,
)
from backend.phase3.data.preprocessor import get_component_slices

logger = get_logger(__name__)

STATS_FILENAME = "file_stats.csv"
STATS_COLUMNS = [
    "uid",
    "source_frames",
    "fps",
    "resampled_frames",
    "downsampled_frames",
    "all_nonzero_frac",
    "all_valid_frac",
    "body_valid_frac",
    "hands_valid_frac",
    "left_hand_valid_frac",
    "right_hand_valid_frac",
    "face_valid_frac",
]
_PROGRESS_EVERY = 5000
_FLUSH_EVERY = 500
_POOL_CHUNKSIZE = 16
_RESERVED_CORES = 4


def stats_path() -> Path:
    return settings.manifest_dir / STATS_FILENAME


def resampled_length(num_frames: int, source_fps: float) -> int:
    """Frame count after linear resampling to TARGET_FPS (mirrors the preprocessor)."""
    if num_frames <= 1 or abs(source_fps - TARGET_FPS) < 1e-6:
        return num_frames
    duration = (num_frames - 1) / source_fps
    return max(1, int(round(duration * TARGET_FPS)) + 1)


def downsampled_length(num_frames: int) -> int:
    """Frame count after mask-aware temporal pooling (odd tail frame is kept)."""
    return -(-num_frames // TEMPORAL_DOWNSAMPLE_FACTOR)


def scan_file(item: tuple[str, str]) -> dict:
    uid, pose_path = item
    try:
        with open(pose_path, "rb") as f:
            pose = Pose.read(f.read())
        conf = np.asarray(pose.body.confidence, dtype=np.float32)
        if conf.shape[1] != 1:
            raise ValueError(f"expected one person, found {conf.shape[1]}")
        conf = conf[:, 0, :]
        slices = get_component_slices(pose.header)
    except Exception as e:
        raise RuntimeError(f"scan failed for uid={uid!r} at {pose_path}: {e}") from e

    valid = conf >= CONFIDENCE_THRESHOLD
    body = np.concatenate(
        [valid[:, slices["POSE_LANDMARKS"]], valid[:, slices["POSE_WORLD_LANDMARKS"]]],
        axis=1,
    )
    left = valid[:, slices["LEFT_HAND_LANDMARKS"]]
    right = valid[:, slices["RIGHT_HAND_LANDMARKS"]]
    face = valid[:, slices["FACE_LANDMARKS"]][:, FACE_INDICES_FLAT]

    source_frames = int(conf.shape[0])
    fps = float(pose.body.fps)
    resampled = resampled_length(source_frames, fps)
    return {
        "uid": uid,
        "source_frames": source_frames,
        "fps": fps,
        "resampled_frames": resampled,
        "downsampled_frames": downsampled_length(resampled),
        "all_nonzero_frac": float((conf > 0).mean()),
        "all_valid_frac": float(valid.mean()),
        "body_valid_frac": float(body.mean()),
        "hands_valid_frac": float(np.concatenate([left, right], axis=1).mean()),
        "left_hand_valid_frac": float(left.mean()),
        "right_hand_valid_frac": float(right.mean()),
        "face_valid_frac": float(face.mean()),
    }


def _load_work_items() -> list[tuple[str, str]]:
    frames = [
        pd.read_csv(settings.manifest_dir / f"manifest_{split}.csv")[
            ["uid", "pose_path"]
        ]
        for split in ("train", "val", "test")
    ]
    df = pd.concat(frames, ignore_index=True)
    if df["uid"].duplicated().any():
        raise ValueError("duplicate uids across manifests")
    return list(zip(df["uid"].astype(str), df["pose_path"].astype(str)))


def _already_scanned(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=["uid"])["uid"].astype(str))


def run_scan(workers: int | None = None) -> Path:
    """Scan all manifest pose files, appending rows to ``file_stats.csv``."""
    out = stats_path()
    items = _load_work_items()
    done = _already_scanned(out)
    todo = [it for it in items if it[0] not in done]
    logger.info(
        f"pose_stats: {len(items)} files total, {len(done)} already scanned, "
        f"{len(todo)} to scan"
    )
    if not todo:
        return out

    workers = workers or max(1, (os.cpu_count() or 2) - _RESERVED_CORES)
    write_header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh, Pool(workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=STATS_COLUMNS)
        if write_header:
            writer.writeheader()
        for n, row in enumerate(
            pool.imap_unordered(scan_file, todo, chunksize=_POOL_CHUNKSIZE), start=1
        ):
            writer.writerow(row)
            if n % _FLUSH_EVERY == 0:
                fh.flush()
            if n % _PROGRESS_EVERY == 0 or n == len(todo):
                logger.info(f"pose_stats: {n}/{len(todo)} scanned this run")
    logger.info(f"pose_stats: scan complete -> {out}")
    return out


if __name__ == "__main__":
    run_scan()
