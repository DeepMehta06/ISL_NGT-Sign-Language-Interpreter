#!/usr/bin/env python
"""SignBridge Phase 3 — single master entry point.

Examples
--------
    python scripts/one_run.py --all
    python scripts/one_run.py --stage03
    python scripts/one_run.py --stage07 --resume
    python scripts/one_run.py --from-stage stage03 --to-stage stage06
    python scripts/one_run.py --stage01 --force

Run from the ``signbridge/`` directory with the ``ml_cuda`` conda
environment active (or via
``conda run -n ml_cuda python scripts/one_run.py ...``).
"""

from __future__ import annotations

# isort: skip_file
import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.logger import get_logger
from backend.phase3 import stages
from backend.phase3.config import settings
from backend.phase3.pipeline_state import COMPLETED, FAILED, STAGE_IDS, PipelineState

logger = get_logger(__name__)

STAGE_FUNCS = {
    "stage01": lambda run_dir, force, resume: stages.stage01_environment(
        run_dir, force
    ),
    "stage02": lambda run_dir, force, resume: stages.stage02_inspection_manifest(
        run_dir, force
    ),
    "stage03": lambda run_dir, force, resume: stages.stage03_dataset_validation(
        run_dir, force
    ),
    "stage04": lambda run_dir, force, resume: stages.stage04_tokenizer(run_dir, force),
    "stage05": lambda run_dir, force, resume: stages.stage05_model_construction(
        run_dir, force
    ),
    "stage06": lambda run_dir, force, resume: stages.stage06_smoke_test(run_dir, force),
    "stage07": lambda run_dir, force, resume: stages.stage07_full_training(
        run_dir, force, resume
    ),
    "stage08": lambda run_dir, force, resume: stages.stage08_evaluation(
        run_dir, run_dir / "checkpoints" / "best_isign.pt", force
    ),
    "stage09": lambda run_dir, force, resume: stages.stage09_multilingual(
        run_dir, force
    ),
    "stage10": lambda run_dir, force, resume: stages.stage10_documentation(
        run_dir, force
    ),
}

STAGE_ARTIFACT_CHECK = {
    "stage01": lambda run_dir: (run_dir / "environment.json").exists(),
    "stage02": lambda run_dir: (run_dir / "inspection_report.json").exists()
    and (settings.manifest_dir / "manifest_train.csv").exists(),
    "stage03": lambda run_dir: (run_dir / "dataset_validation.json").exists(),
    "stage04": lambda run_dir: (run_dir / "tokenizer_report.json").exists(),
    "stage05": lambda run_dir: (run_dir / "model_validation.json").exists(),
    "stage06": lambda run_dir: (run_dir / "smoke_test_result.json").exists()
    and (run_dir / "checkpoints" / "smoke_test_final.pt").exists(),
    "stage07": lambda run_dir: (run_dir / "checkpoints" / "best_isign.pt").exists(),
    "stage08": lambda run_dir: (run_dir / "test_eval" / "report.json").exists(),
    "stage09": lambda run_dir: (run_dir / "multilingual_report.json").exists(),
    "stage10": lambda run_dir: (run_dir / "reports" / "final_report.md").exists(),
}


def resolve_run_dir(run_id: str | None) -> tuple[str, Path]:
    latest_pointer = settings.runs_dir / "latest.txt"
    if run_id is None:
        if latest_pointer.exists():
            run_id = latest_pointer.read_text().strip()
        else:
            run_id = time.strftime("phase3_%Y%m%d_%H%M%S")
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_pointer.write_text(run_id)
    return run_id, run_dir


def print_banner(run_id: str) -> None:
    print("=" * 60)
    print("SIGNBRIDGE PHASE 3")
    print(f"RUN ID: {run_id}")
    print("=" * 60)


def run_stage(
    stage_id: str, run_dir: Path, force: bool, resume: bool, state: PipelineState
) -> None:
    idx = int(stage_id[-2:])
    print(f"\n[STAGE {idx:02d}/10] {stage_id}")
    print("-" * 40)

    blocking = state.any_failed_before(stage_id)
    if blocking:
        print(f"STAGE STATUS:\n  FAILED (blocked by earlier failed stage: {blocking})")
        raise SystemExit(1)

    if state.status(stage_id) == COMPLETED and not force:
        check = STAGE_ARTIFACT_CHECK[stage_id]
        if check(run_dir):
            print(
                f"Already COMPLETED and artifacts verified — skipping. detail={state.data['stages'][stage_id]['detail']}"
            )
            print("STAGE STATUS:\n  COMPLETED (skipped)")
            return
        logger.warning(
            f"{stage_id} marked COMPLETED but artifact verification failed — re-running."
        )

    state.mark_running(stage_id)
    t0 = time.time()
    try:
        detail = STAGE_FUNCS[stage_id](run_dir, force, resume)
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"HARD STOP in {stage_id}: {e}\n{tb}")
        state.mark_failed(stage_id, detail=f"{e}")
        print(f"STAGE STATUS:\n  FAILED\n{tb}")
        raise SystemExit(1)

    elapsed = time.time() - t0
    check = STAGE_ARTIFACT_CHECK[stage_id]
    if not check(run_dir):
        msg = f"{stage_id} completed without error but expected artifacts are missing."
        state.mark_failed(stage_id, detail=msg)
        print(f"STAGE STATUS:\n  FAILED\n{msg}")
        raise SystemExit(1)

    state.mark_completed(stage_id, detail=str(detail)[:500])
    print(f"STAGE STATUS:\n  COMPLETED (elapsed {elapsed:.1f}s)")
    next_idx = idx + 1
    print(
        f"NEXT STAGE:\n  {'stage%02d' % next_idx if next_idx <= 10 else 'none — pipeline complete'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SignBridge Phase 3 master runner")
    parser.add_argument("--all", action="store_true")
    for s in STAGE_IDS:
        parser.add_argument(f"--{s}", action="store_true")
    parser.add_argument("--from-stage", dest="from_stage", choices=STAGE_IDS)
    parser.add_argument("--to-stage", dest="to_stage", choices=STAGE_IDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", dest="run_id", default=None)
    parser.add_argument("--config", dest="config", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_id, run_dir = resolve_run_dir(args.run_id)
    print_banner(run_id)
    state = PipelineState(run_dir, run_id)

    if args.all:
        selected = STAGE_IDS
    elif args.from_stage or args.to_stage:
        start = STAGE_IDS.index(args.from_stage) if args.from_stage else 0
        end = STAGE_IDS.index(args.to_stage) if args.to_stage else len(STAGE_IDS) - 1
        selected = STAGE_IDS[start : end + 1]
    else:
        selected = [s for s in STAGE_IDS if getattr(args, s)]

    if not selected:
        parser.error(
            "Nothing to run — pass --all, one or more --stageNN flags, or --from-stage/--to-stage."
        )

    for stage_id in selected:
        run_stage(stage_id, run_dir, args.force, args.resume, state)


if __name__ == "__main__":
    main()
