#!/usr/bin/env python
"""Convenience wrapper: run Stage 01 + Stage 02 (environment + inspection + manifest)."""

# isort: skip_file
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.phase3 import stages
from backend.phase3.config import settings

if __name__ == "__main__":
    run_dir = settings.runs_dir / "manual_inspection"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(stages.stage01_environment(run_dir))
    print(stages.stage02_inspection_manifest(run_dir))
