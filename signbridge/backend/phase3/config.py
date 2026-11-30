"""Phase 3 configuration.

Separate from ``backend.core.config`` (Phase 1/2 classifier config) so that
Phase 1/2 code and configuration are never touched. All Phase 3 paths and
constants are defined here — no magic numbers or hardcoded paths elsewhere
in ``backend/phase3``.

Values can be overridden via environment variables prefixed ``PHASE3_`` or a
``.env`` file at the repository root.
"""

from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Phase3Settings(BaseSettings):
    """Phase 3 configuration: dataset paths, run directories, device."""

    model_config = SettingsConfigDict(
        env_prefix="PHASE3_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    device: str = Field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu",
        description="PyTorch device. Auto-detects CUDA.",
    )

    # ── Repository layout ───────────────────────────────────────────────────
    repo_root: Path = Field(
        default=Path(__file__).resolve().parents[3],
        description="Absolute path to the repository root (contains Datasets/, signbridge/).",
    )
    signbridge_root: Path = Field(
        default=Path(__file__).resolve().parents[2],
        description="Absolute path to signbridge/.",
    )

    # ── iSign source dataset (never modified — raw source of truth) ────────
    # Raw split-zip archive parts have been deleted (extraction is complete
    # and verified — 127,237/127,237 .pose files, 0 missing, 0 corrupt). This
    # now only needs to resolve isign_csv; isign_pose_archive_parts/isign_dir
    # are kept for re-extraction only if the raw archives are ever restored.
    isign_dir: Path = Field(
        default=Path("D:/Isign data/raw"),
        description="Root of the raw iSign v1.1 dataset (CSV + zip archive parts, if present).",
    )
    isign_csv: Path = Field(
        default=Path("D:/Isign data/raw/iSign_v1.1.csv"),
        description="iSign v1.1 uid,text manifest CSV.",
    )
    isign_pose_archive_parts: list[str] = Field(
        default=[
            "iSign-poses_v1.1_part_aa",
            "iSign-poses_v1.1_part_ab",
            "iSign-poses_v1.1_part_ac",
            "iSign-poses_v1.1_part_ad",
        ],
        description="Ordered split-zip part filenames (raw byte split, concatenate in order).",
    )
    isign_pose_zip_entry_prefix: str = Field(
        default="iSign-poses_v1.1/",
        description="Common path prefix of .pose entries inside the archive.",
    )

    # ── Extracted / working dataset storage ─────────────────────────────────
    # Lives on the secondary disk (D:) permanently: raw archive parts and the
    # extracted ~230GB .pose corpus don't fit on the primary disk together.
    # Extraction (data/archive_extractor.py) reads the split archive parts
    # directly via a virtual multi-part file reader — no full concatenated
    # copy is ever written to disk. Verified complete on 2026-10-09:
    # 127,237/127,237 .pose files, 0 missing, 0 zero-byte, sample parse OK.
    data_disk_root: Path = Field(
        default=Path("D:/Isign data/extracted"),
        description="Root directory for the extracted iSign pose corpus and manifests.",
    )

    @property
    def poses_extracted_dir(self) -> Path:
        return self.data_disk_root / "poses"

    # ── Phase 3 code / run artefact layout (inside signbridge/, small files) ─
    @property
    def phase3_dir(self) -> Path:
        return self.signbridge_root / "backend" / "phase3"

    @property
    def manifest_dir(self) -> Path:
        return self.data_disk_root / "manifests"

    @property
    def processed_dir(self) -> Path:
        return self.data_disk_root / "processed"

    @property
    def runs_dir(self) -> Path:
        return self.signbridge_root / "runs" / "phase3"

    @property
    def checkpoints_dir(self) -> Path:
        return self.phase3_dir / "models" / "checkpoints"

    @property
    def docs_dir(self) -> Path:
        return self.signbridge_root / "docs"

    @property
    def diagrams_dir(self) -> Path:
        return self.signbridge_root / "docs" / "diagrams"

    def ensure_dirs(self) -> None:
        """Create all Phase 3 working directories if missing.

        Directories on the primary disk (signbridge_root-relative) are
        required and any failure to create them is fatal. Directories on
        the secondary data disk (``data_disk_root``, e.g. an external drive)
        are best-effort at import time: that disk can be temporarily
        unavailable (unplugged, spun down, a flaky USB connection) without
        breaking code paths — tokenizer/model construction, tests, etc.
        — that never touch the dataset. Failures there are logged, not
        raised; the first real dataset access will surface a clear error.
        """
        import warnings

        for d in (self.runs_dir, self.checkpoints_dir, self.diagrams_dir):
            d.mkdir(parents=True, exist_ok=True)

        for d in (
            self.poses_extracted_dir,
            self.manifest_dir,
            self.processed_dir,
        ):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                warnings.warn(
                    f"Could not create Phase 3 data-disk directory {d} ({e}). "
                    f"The data disk ({self.data_disk_root}) may be disconnected — "
                    f"dataset-dependent stages will fail until it is reachable again.",
                    stacklevel=2,
                )


settings = Phase3Settings()
settings.ensure_dirs()
