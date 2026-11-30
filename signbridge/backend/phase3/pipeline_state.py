"""Persistent, resumable stage state machine for one_run.py.

State lives at runs/phase3/{run_id}/state.json. Stage statuses are one of
PENDING, RUNNING, COMPLETED, FAILED. A FAILED stage stops the whole pipeline
— no later stage may run until it is fixed and re-run successfully.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from backend.core.logger import get_logger

logger = get_logger(__name__)

STAGE_IDS = [f"stage{n:02d}" for n in range(1, 11)]
PENDING, RUNNING, COMPLETED, FAILED = "PENDING", "RUNNING", "COMPLETED", "FAILED"


class PipelineState:
    def __init__(self, run_dir: Path, run_id: str):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.path = self.run_dir / "state.json"
        if self.path.exists():
            with open(self.path) as f:
                self.data = json.load(f)
        else:
            self.data = {
                "run_id": run_id,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "stages": {
                    s: {
                        "status": PENDING,
                        "started_at": None,
                        "completed_at": None,
                        "detail": "",
                        "artifacts": [],
                    }
                    for s in STAGE_IDS
                },
            }
            self._save()

    def _save(self) -> None:
        self.data["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = self.path.with_suffix(".json.partial")
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2)
        tmp.replace(self.path)

    def status(self, stage_id: str) -> str:
        return self.data["stages"][stage_id]["status"]

    def any_failed_before(self, stage_id: str) -> str | None:
        idx = STAGE_IDS.index(stage_id)
        for s in STAGE_IDS[:idx]:
            if self.data["stages"][s]["status"] == FAILED:
                return s
        return None

    def mark_running(self, stage_id: str, detail: str = "") -> None:
        self.data["stages"][stage_id] = {
            "status": RUNNING,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "completed_at": None,
            "detail": detail,
            "artifacts": [],
        }
        self._save()

    def mark_completed(
        self, stage_id: str, detail: str = "", artifacts: list[str] | None = None
    ) -> None:
        self.data["stages"][stage_id]["status"] = COMPLETED
        self.data["stages"][stage_id]["completed_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        self.data["stages"][stage_id]["detail"] = detail
        self.data["stages"][stage_id]["artifacts"] = artifacts or []
        self._save()

    def mark_failed(self, stage_id: str, detail: str) -> None:
        self.data["stages"][stage_id]["status"] = FAILED
        self.data["stages"][stage_id]["completed_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        self.data["stages"][stage_id]["detail"] = detail
        self._save()

    def reset(self) -> None:
        for s in STAGE_IDS:
            self.data["stages"][s] = {
                "status": PENDING,
                "started_at": None,
                "completed_at": None,
                "detail": "",
                "artifacts": [],
            }
        self._save()
