"""START SESSION -> capture signing -> STOP SESSION -> InferencePipeline.

NOTE on scope: live webcam capture -> pose_format.Pose bridging (MediaPipe
Holistic streaming into a Pose buffer) is a separate integration effort not
covered by this Phase 3 implementation — Phase 1's `backend/pose/extractor.py`
produces a different, flattened 130-value format for the isolated-sign
CNN+LSTM classifier and is not reused here. `Session` accepts an already
-captured `.pose` file path (e.g. from a recording, or a future capture
bridge) so the rest of the inference pipeline is real and testable today.
Automatic sentence-boundary detection is explicitly out of scope (spec §26).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from pose_format import Pose

from backend.core.logger import get_logger
from backend.phase3.inference.pipeline import InferencePipeline, InferenceResult

logger = get_logger(__name__)


class SessionState(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"
    STOPPED = "stopped"


@dataclass
class Session:
    pipeline: InferencePipeline
    state: SessionState = SessionState.IDLE
    started_at: float | None = None
    stopped_at: float | None = None
    _result: InferenceResult | None = field(default=None, repr=False)

    def start(self) -> None:
        if self.state == SessionState.ACTIVE:
            raise RuntimeError("Session already active")
        self.state = SessionState.ACTIVE
        self.started_at = time.time()
        logger.info("Session started")

    def stop(self, pose_path: str | Path, target_lang: str = "en") -> InferenceResult:
        if self.state != SessionState.ACTIVE:
            raise RuntimeError(f"Cannot stop a session in state={self.state}")
        self.stopped_at = time.time()
        self.state = SessionState.STOPPED
        duration = self.stopped_at - self.started_at
        logger.info(
            f"Session stopped after {duration:.2f}s, running inference on {pose_path}"
        )

        with open(pose_path, "rb") as f:
            pose = Pose.read(f.read())

        self._result = self.pipeline.run(pose, target_lang=target_lang)
        return self._result
