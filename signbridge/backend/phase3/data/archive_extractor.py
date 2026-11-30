"""Extracts the split, zipped iSign v1.1 pose archive to individual .pose files.

The source archive ships as four raw byte-split chunks
(``iSign-poses_v1.1_part_a{a,b,c,d}``) that together form one valid (ZIP64)
zip — but the central directory can only be read once they're treated as a
single contiguous stream. Concatenating them into a real file first would
need ~170GB of extra disk space *in addition to* the ~266GB the extracted
``.pose`` files need (DEFLATE gives ~1.56x expansion on decompression,
measured on a real sample), which does not fit in the space available.

Instead, :class:`MultiPartReader` presents the four part files as one
seekable, read-only file-like object, so :class:`zipfile.ZipFile` can read
the ZIP64 central directory and extract members directly — no concatenated
copy is ever written to disk.

Per project instruction, this module only ever *creates* new files under
``settings.poses_extracted_dir``. It never moves, modifies, or deletes the
original archive parts — that decision is left entirely to the user.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from backend.core.logger import get_logger
from backend.phase3.config import settings

logger = get_logger(__name__)

_COPY_CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB


class MultiPartReader:
    """Read-only, seekable view over several files concatenated logically.

    Implements the subset of the file protocol :class:`zipfile.ZipFile`
    needs (``read``, ``seek``, ``tell``, ``seekable``) without ever
    materializing the concatenation on disk.
    """

    def __init__(self, paths: list[Path]):
        self._paths = list(paths)
        self._sizes = [p.stat().st_size for p in self._paths]
        self._cum_offsets = [0]
        for s in self._sizes:
            self._cum_offsets.append(self._cum_offsets[-1] + s)
        self._total_size = self._cum_offsets[-1]
        self._pos = 0
        self._fh = None
        self._fh_index: int | None = None

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            new_pos = offset
        elif whence == 1:
            new_pos = self._pos + offset
        elif whence == 2:
            new_pos = self._total_size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def _locate(self, pos: int) -> tuple[int, int]:
        for i in range(len(self._paths)):
            if self._cum_offsets[i] <= pos < self._cum_offsets[i + 1]:
                return i, pos - self._cum_offsets[i]
        if pos == self._total_size and self._paths:
            return len(self._paths) - 1, self._sizes[-1]
        raise ValueError(f"position {pos} out of range [0, {self._total_size}]")

    def _ensure_open(self, index: int) -> None:
        if self._fh_index != index:
            if self._fh is not None:
                self._fh.close()
            self._fh = open(self._paths[index], "rb")
            self._fh_index = index

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._total_size - self._pos
        out = bytearray()
        remaining = size
        while remaining > 0 and self._pos < self._total_size:
            idx, local_off = self._locate(self._pos)
            self._ensure_open(idx)
            self._fh.seek(local_off)
            part_remaining = self._sizes[idx] - local_off
            to_read = min(remaining, part_remaining)
            chunk = self._fh.read(to_read)
            if not chunk:
                break
            out += chunk
            self._pos += len(chunk)
            remaining -= len(chunk)
        return bytes(out)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._fh_index = None

    def __enter__(self) -> "MultiPartReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class ExtractionResult:
    num_members_total: int
    num_pose_members: int
    num_extracted: int
    num_skipped_existing: int
    stopped_early: bool


def _part_paths() -> list[Path]:
    paths = [settings.isign_dir / name for name in settings.isign_pose_archive_parts]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing archive part: {p}")
    return paths


def extract_all_poses(limit_bytes: int | None = None) -> ExtractionResult:
    """Extract every ``*.pose`` member directly from the split archive parts.

    Resumable at the per-file level: a member is skipped if the target file
    already exists with the exact expected (uncompressed) size. Pass
    ``limit_bytes`` to cap how much uncompressed data is written this run
    (e.g. when disk space is limited) — already-extracted files still count
    toward the budget so repeated capped runs make steady, non-overlapping
    progress; call again without a limit later to finish the rest.
    """
    parts = _part_paths()
    out_dir = settings.poses_extracted_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Opening split archive via MultiPartReader: {[p.name for p in parts]}")
    with MultiPartReader(parts) as reader, zipfile.ZipFile(reader) as zf:
        infos = zf.infolist()
        pose_infos = [i for i in infos if i.filename.endswith(".pose")]
        logger.info(
            f"Archive contains {len(infos)} entries, {len(pose_infos)} are .pose files"
        )

        extracted = 0
        skipped = 0
        bytes_written = 0
        stopped_early = False
        for n, info in enumerate(pose_infos, start=1):
            if limit_bytes is not None and bytes_written >= limit_bytes:
                logger.info(
                    f"Reached extraction budget ({limit_bytes / 1e9:.1f} GB) at "
                    f"{n}/{len(pose_infos)} entries — stopping early (resumable)."
                )
                stopped_early = True
                break

            uid = Path(info.filename).name  # "<uid>.pose"
            target = out_dir / uid
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
            else:
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=_COPY_CHUNK_SIZE)
                extracted += 1
            bytes_written += info.file_size

            if n % 2000 == 0 or n == len(pose_infos):
                logger.info(
                    f"  extraction progress: {n}/{len(pose_infos)} "
                    f"(extracted={extracted}, already_present={skipped}, "
                    f"written={bytes_written / 1e9:.1f} GB)"
                )

    result = ExtractionResult(
        num_members_total=len(infos),
        num_pose_members=len(pose_infos),
        num_extracted=extracted,
        num_skipped_existing=skipped,
        stopped_early=stopped_early,
    )
    logger.info(f"Extraction {'paused' if stopped_early else 'complete'}: {result}")
    return result


def run_full_extraction(limit_bytes: int | None = None) -> ExtractionResult:
    return extract_all_poses(limit_bytes=limit_bytes)


if __name__ == "__main__":
    run_full_extraction()
