import pytest

from backend.phase3.data.pose_stats import (
    STATS_COLUMNS,
    downsampled_length,
    resampled_length,
    scan_file,
)


class TestLengthFormulas:
    def test_resample_is_identity_at_target_fps(self):
        assert resampled_length(250, 25.0) == 250

    def test_resample_from_30_fps(self):
        assert resampled_length(61, 30.0) == 51

    def test_resample_from_29_fps(self):
        assert resampled_length(59, 29.0) == 51

    def test_resample_single_frame_untouched(self):
        assert resampled_length(1, 30.0) == 1

    def test_downsample_even(self):
        assert downsampled_length(100) == 50

    def test_downsample_odd_keeps_tail_frame(self):
        assert downsampled_length(101) == 51

    def test_downsample_single_frame(self):
        assert downsampled_length(1) == 1


class TestScanFile:
    @pytest.fixture
    def stats(self, sample_pose_path):
        if not sample_pose_path.exists():
            pytest.skip("sample.pose fixture not available")
        return scan_file(("sample", str(sample_pose_path)))

    def test_columns_match_schema(self, stats):
        assert list(stats) == STATS_COLUMNS

    def test_fractions_are_probabilities(self, stats):
        for key in STATS_COLUMNS:
            if key.endswith("_frac"):
                assert 0.0 <= stats[key] <= 1.0, key

    def test_lengths_agree_with_preprocessor(self, stats, sample_pose):
        from backend.phase3.data.preprocessor import PosePreprocessor

        assert stats["source_frames"] == sample_pose.body.data.shape[0]
        assert (
            stats["downsampled_frames"]
            == PosePreprocessor().process(sample_pose).length
        )

    def test_unreadable_file_raises_with_uid(self, tmp_path):
        bad = tmp_path / "bad.pose"
        bad.write_bytes(b"not a pose file")
        with pytest.raises(RuntimeError, match="uid='broken'"):
            scan_file(("broken", str(bad)))
