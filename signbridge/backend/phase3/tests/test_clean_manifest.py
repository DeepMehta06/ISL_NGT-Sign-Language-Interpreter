import pandas as pd
import pytest

from backend.phase3.config import settings
from backend.phase3.data import clean_manifest
from backend.phase3.data.pose_stats import STATS_COLUMNS

SPLIT_ROWS = {
    "train": [
        ("a-1", "hello there", 100, 0.95),
        ("a-2", "", 100, 0.95),
        ("b-1", "good morning", 100, 0.20),
        ("b-2", "  ", 100, 0.10),
        ("c-1", "long clip", 700, 0.90),
    ],
    "val": [
        ("d-1", "thank you", 80, 0.90),
        ("d-2", "smudged", 80, 0.30),
        ("d-3", "long but fine", 700, 0.90),
    ],
    "test": [("e-1", "see you", 60, 0.99)],
}


def _stats_row(uid, downsampled, valid):
    row = dict.fromkeys(STATS_COLUMNS, 0.0)
    row.update(
        uid=uid,
        source_frames=downsampled * 2,
        fps=25.0,
        resampled_frames=downsampled * 2,
        downsampled_frames=downsampled,
        all_nonzero_frac=valid,
        all_valid_frac=valid,
    )
    return row


@pytest.fixture
def manifest_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_disk_root", tmp_path)
    out = settings.manifest_dir
    out.mkdir(parents=True)
    stats = []
    for split, rows in SPLIT_ROWS.items():
        pd.DataFrame(
            [(u, t, f"/poses/{u}.pose") for u, t, _, _ in rows],
            columns=["uid", "text", "pose_path"],
        ).to_csv(out / f"manifest_{split}.csv", index=False)
        stats += [_stats_row(u, d, v) for u, _, d, v in rows]
    pd.DataFrame(stats).to_csv(out / "file_stats.csv", index=False)
    return out


class TestBuildCleanManifest:
    def test_removal_counts(self, manifest_env):
        s = clean_manifest.build_clean_manifest(force=True)
        assert s.rows_in == 9
        assert s.removed_empty_text == 1
        assert s.removed_bad_recording == 2
        assert s.removed_both == 1
        assert s.removed_over_length_train == 1
        assert s.rows_out == 4

    def test_kept_rows_per_split(self, manifest_env):
        s = clean_manifest.build_clean_manifest(force=True)
        assert s.per_split["train"] == {"rows_in": 5, "rows_out": 1}
        assert s.per_split["val"] == {"rows_in": 3, "rows_out": 2}
        assert s.per_split["test"] == {"rows_in": 1, "rows_out": 1}

    def test_length_cutoff_applies_to_train_only(self, manifest_env):
        clean_manifest.build_clean_manifest(force=True)
        train = pd.read_csv(manifest_env / "manifest_train_clean.csv")
        val = pd.read_csv(manifest_env / "manifest_val_clean.csv")
        assert sorted(train["uid"]) == ["a-1"]
        assert sorted(val["uid"]) == ["d-1", "d-3"]
        assert val.set_index("uid").loc["d-3", "src_length"] == 700

    def test_removed_rows_report_reasons(self, manifest_env):
        clean_manifest.build_clean_manifest(force=True)
        removed = pd.read_csv(manifest_env / "removed_rows.csv").set_index("uid")
        assert removed.loc["a-2", "reason"] == "empty_text"
        assert removed.loc["b-1", "reason"] == "bad_recording"
        assert removed.loc["b-2", "reason"] == "empty_text+bad_recording"
        assert removed.loc["c-1", "reason"] == "over_length_cutoff"
        assert "d-3" not in removed.index

    def test_length_cutoff_candidate_counts_use_quality_filtered_rows(
        self, manifest_env
    ):
        s = clean_manifest.build_clean_manifest(force=True)
        assert s.rows_over_length_cutoff["600"] == {"train": 1, "val": 1, "test": 0}
        assert s.rows_over_length_cutoff["800"] == {"train": 0, "val": 0, "test": 0}

    def test_original_manifests_untouched(self, manifest_env):
        before = (manifest_env / "manifest_train.csv").read_bytes()
        clean_manifest.build_clean_manifest(force=True)
        assert (manifest_env / "manifest_train.csv").read_bytes() == before

    def test_unscanned_rows_raise(self, manifest_env):
        stats = pd.read_csv(manifest_env / "file_stats.csv")
        stats.iloc[:-1].to_csv(manifest_env / "file_stats.csv", index=False)
        with pytest.raises(ValueError, match="no entry"):
            clean_manifest.build_clean_manifest(force=True)
