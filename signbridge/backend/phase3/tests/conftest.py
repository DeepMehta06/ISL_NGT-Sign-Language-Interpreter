from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_pose_path() -> Path:
    return FIXTURES_DIR / "sample.pose"


@pytest.fixture
def sample_pose(sample_pose_path):
    from pose_format import Pose

    with open(sample_pose_path, "rb") as f:
        return Pose.read(f.read())
