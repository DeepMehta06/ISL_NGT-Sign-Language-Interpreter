#!/usr/bin/env python
"""Convenience wrapper: full training (Stage 07). Equivalent to:
python scripts/one_run.py --stage07 [--resume]
"""

# isort: skip_file
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.phase3.config import settings
from backend.phase3.stages import stage07_full_training

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or "phase3_full_training"
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result = stage07_full_training(run_dir, resume=args.resume)
    print(result)
