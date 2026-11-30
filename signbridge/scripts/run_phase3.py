#!/usr/bin/env python
"""Phase 3 runner, matching the Phase 1/2 `run_phase_N.py` convention (RULES.md §14).

Runs Stages 01-06 + 08-10 automatically (everything except Stage 07 full
training, which is long-running and must be started explicitly by the user
via `python scripts/one_run.py --stage07 --resume`).
"""

# isort: skip_file
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.logger import get_logger
from backend.phase3.pipeline_state import PipelineState

logger = get_logger(__name__)

AUTOMATED_STAGES = ["stage01", "stage02", "stage03", "stage04", "stage05", "stage06"]


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from one_run import resolve_run_dir, run_stage

    run_id, run_dir = resolve_run_dir(None)
    state = PipelineState(run_dir, run_id)
    for stage_id in AUTOMATED_STAGES:
        try:
            run_stage(stage_id, run_dir, force=False, resume=False, state=state)
        except SystemExit as e:
            return e.code or 1

    logger.info(
        "Stages 01-06 complete. Stage 07 (full training) is NOT started automatically — "
        "run `python scripts/one_run.py --stage07 --resume` when ready."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
