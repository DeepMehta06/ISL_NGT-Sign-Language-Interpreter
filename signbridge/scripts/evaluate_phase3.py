#!/usr/bin/env python
"""Convenience wrapper: run Stage 08 test-set evaluation against a checkpoint."""

# isort: skip_file
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.phase3.config import settings
from backend.phase3.stages import stage08_evaluation

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or "phase3_evaluation"
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(stage08_evaluation(run_dir, Path(args.checkpoint)))
