"""Implementations of Stages 01-10 (see docs/phases/PHASE_3.md).

Each stage function takes a run directory and returns a small JSON-able
detail dict; on any unexpected failure it raises (the caller/`one_run.py`
persists FAILED state and stops the pipeline — nothing here catches and
continues silently).
"""

from __future__ import annotations

import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader

from backend.core.logger import get_logger
from backend.phase3 import constants as C
from backend.phase3.config import settings
from backend.phase3.data import archive_extractor, manifest_builder
from backend.phase3.data.collator import Phase3Collator
from backend.phase3.data.isign_dataset import IsignDataset
from backend.phase3.data.preprocessor import PosePreprocessor, get_component_slices
from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.models.translator import Phase3Translator
from backend.phase3.training.trainer import Trainer, TrainerConfig

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────
# Stage 01 — environment + repository + dataset integrity
# ─────────────────────────────────────────────────────────────────────────
def stage01_environment(run_dir: Path, force: bool = False) -> dict:
    info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "ram_total_gb": psutil.virtual_memory().total / 1e9,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_properties(0).name
        info["gpu_total_mem_gb"] = (
            torch.cuda.get_device_properties(0).total_memory / 1e9
        )
        info["gpu_allocated_mem_gb"] = torch.cuda.memory_allocated() / 1e9
        info["gpu_reserved_mem_gb"] = torch.cuda.memory_reserved() / 1e9
    logger.info(f"Environment: {info}")

    if not settings.isign_csv.exists():
        raise FileNotFoundError(f"iSign manifest CSV not found: {settings.isign_csv}")

    n_extracted = sum(1 for _ in settings.poses_extracted_dir.glob("*.pose"))
    info["poses_already_extracted"] = n_extracted
    logger.info(
        f"Found {n_extracted} already-extracted .pose files at {settings.poses_extracted_dir}"
    )

    if n_extracted < 100:  # sanity threshold: dataset clearly not extracted yet
        parts_present = all(
            (settings.isign_dir / p).exists() for p in settings.isign_pose_archive_parts
        )
        if not parts_present:
            raise FileNotFoundError(
                f"Neither extracted poses nor the raw archive parts were found "
                f"under {settings.isign_dir}."
            )
        logger.info(
            "Pose corpus not yet extracted — extracting directly from the split "
            "archive parts (no intermediate concatenated copy is written)."
        )
        result = archive_extractor.run_full_extraction()
        info["extraction_result"] = result.__dict__

    (run_dir / "environment.json").write_text(json.dumps(info, indent=2, default=str))
    return info


# ─────────────────────────────────────────────────────────────────────────
# Stage 02 — iSign inspection + manifest construction
# ─────────────────────────────────────────────────────────────────────────
def stage02_inspection_manifest(run_dir: Path, force: bool = False) -> dict:
    from pose_format import Pose

    pose_files = list(settings.poses_extracted_dir.glob("*.pose"))
    if not pose_files:
        raise FileNotFoundError(
            f"No extracted .pose files found in {settings.poses_extracted_dir}"
        )

    sample_n = min(25, len(pose_files))
    sample_files = random.sample(pose_files, sample_n)
    component_report = None
    for p in sample_files:
        with open(p, "rb") as f:
            pose = Pose.read(f.read())
        slices = get_component_slices(pose.header)
        total_points = sum(s.stop - s.start for s in slices.values())
        if total_points != C.TOTAL_RAW_POINTS:
            raise ValueError(
                f"{p.name}: expected {C.TOTAL_RAW_POINTS} total points, got {total_points}"
            )
        if component_report is None:
            component_report = {
                name: (sl.stop - sl.start) for name, sl in slices.items()
            }

    logger.info(f"Spot-checked {sample_n} pose files: components={component_report}")

    summary = manifest_builder.build_manifest(force=force)
    report = {
        "component_spot_check": component_report,
        "spot_checked_files": sample_n,
        "manifest_summary": summary.__dict__,
    }
    (run_dir / "inspection_report.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    return report


# ─────────────────────────────────────────────────────────────────────────
# Stage 03 — dataset preprocessing pipeline validation
# ─────────────────────────────────────────────────────────────────────────
def stage03_dataset_validation(
    run_dir: Path, force: bool = False, sample_size: int = 2000
) -> dict:
    tokenizer = Phase3Tokenizer()
    train_manifest = settings.manifest_dir / "manifest_train.csv"
    ds = IsignDataset(train_manifest, tokenizer)

    n = min(sample_size, len(ds))
    idxs = random.sample(range(len(ds)), n)
    seq_lengths, target_lengths, truncated_count = [], [], 0
    for i in idxs:
        item = ds[i]
        seq_lengths.append(item["src_length"])
        target_lengths.append(item["target_length"])
        if item["target_was_truncated"]:
            truncated_count += 1

    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=True,
        collate_fn=Phase3Collator(tokenizer.pad_token_id),
    )
    batch = next(iter(loader))
    assert batch["body"].shape[2] == C.BODY_INPUT_DIM
    assert batch["hands"].shape[2] == C.HANDS_INPUT_DIM
    assert batch["face"].shape[2] == C.FACE_INPUT_DIM
    assert not torch.isnan(batch["body"]).any()

    stats = {
        "sampled_n": n,
        "seq_length_mean": float(np.mean(seq_lengths)),
        "seq_length_p50": float(np.percentile(seq_lengths, 50)),
        "seq_length_p95": float(np.percentile(seq_lengths, 95)),
        "seq_length_max": int(np.max(seq_lengths)),
        "target_length_mean": float(np.mean(target_lengths)),
        "target_length_p95": float(np.percentile(target_lengths, 95)),
        "target_truncated_fraction": truncated_count / n,
        "note": "sampled statistics (random subset of train split), not a full-corpus scan",
    }
    logger.info(f"Dataset validation stats: {stats}")

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_hist(
        seq_lengths,
        "Source sequence length (frames, post-downsample)",
        plots_dir / "sequence_length_distribution.png",
    )
    _plot_hist(
        target_lengths,
        "Target token length",
        plots_dir / "target_token_length_distribution.png",
    )

    (run_dir / "dataset_validation.json").write_text(json.dumps(stats, indent=2))
    return stats


def _plot_hist(values, title, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=40, color="#5B8DEF", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(title)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    fig.savefig(str(out_path).replace(".png", ".svg"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────
# Stage 04 — tokenizer preparation + token statistics
# ─────────────────────────────────────────────────────────────────────────
def stage04_tokenizer(run_dir: Path, force: bool = False) -> dict:
    tokenizer = Phase3Tokenizer()
    info = {
        "vocab_size": tokenizer.vocab_size,
        "num_added_special_tokens": tokenizer.num_added_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "unk_token_id": tokenizer.unk_token_id,
    }
    logger.info(f"Tokenizer: {info}")
    (run_dir / "tokenizer_report.json").write_text(json.dumps(info, indent=2))
    return info


# ─────────────────────────────────────────────────────────────────────────
# Stage 05 — model construction + synthetic-data validation (spec section 21)
# ─────────────────────────────────────────────────────────────────────────
def stage05_model_construction(run_dir: Path, force: bool = False) -> dict:
    tokenizer = Phase3Tokenizer()
    model = Phase3Translator(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0, "model has zero parameters"

    device = settings.device
    model = model.to(device)

    bsz, t, s = 2, 9, 6
    body = torch.randn(bsz, t, C.BODY_INPUT_DIM, device=device)
    body_valid = torch.randint(
        0, 2, (bsz, t, C.BODY_INPUT_DIM // 3), device=device
    ).float()
    hands = torch.randn(bsz, t, C.HANDS_INPUT_DIM, device=device)
    hands_valid = torch.randint(
        0, 2, (bsz, t, C.HANDS_INPUT_DIM // 3), device=device
    ).float()
    face = torch.randn(bsz, t, C.FACE_INPUT_DIM, device=device)
    face_valid = torch.randint(
        0, 2, (bsz, t, C.FACE_INPUT_DIM // 3), device=device
    ).float()
    src_pad = torch.zeros(bsz, t, dtype=torch.bool, device=device)
    target_ids = torch.randint(3, tokenizer.vocab_size, (bsz, s), device=device)
    target_pad = torch.zeros(bsz, s, dtype=torch.bool, device=device)

    model.train()
    if device == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(
                body,
                body_valid,
                hands,
                hands_valid,
                face,
                face_valid,
                src_pad,
                target_ids,
                target_pad,
            )
    else:
        logits = model(
            body,
            body_valid,
            hands,
            hands_valid,
            face,
            face_valid,
            src_pad,
            target_ids,
            target_pad,
        )

    checks = {
        "output_shape_correct": tuple(logits.shape) == (bsz, s, tokenizer.vocab_size),
        "no_nan": not torch.isnan(logits.float()).any().item(),
        "no_inf": not torch.isinf(logits.float()).any().item(),
        "param_count": n_params,
        "device": device,
    }
    loss = logits.float().sum()
    loss.backward()
    checks["gradients_flow"] = any(
        p.grad is not None and p.grad.norm().item() > 0 for p in model.parameters()
    )
    assert all(
        checks[k]
        for k in ("output_shape_correct", "no_nan", "no_inf", "gradients_flow")
    ), checks

    logger.info(f"Stage 05 model validation: {checks}")
    (run_dir / "model_validation.json").write_text(
        json.dumps(checks, indent=2, default=str)
    )
    return checks


# ─────────────────────────────────────────────────────────────────────────
# Stage 06 — 5,000-sample smoke test
# ─────────────────────────────────────────────────────────────────────────
def stage06_smoke_test(run_dir: Path, force: bool = False) -> dict:
    tokenizer = Phase3Tokenizer()
    train_manifest = settings.manifest_dir / "manifest_train.csv"
    val_manifest = settings.manifest_dir / "manifest_val.csv"

    full_train = pd.read_csv(train_manifest)
    n = min(C.SMOKE_TEST_NUM_SAMPLES, len(full_train))
    smoke_train_path = run_dir / "smoke_train_manifest.csv"
    full_train.sample(n=n, random_state=42).to_csv(smoke_train_path, index=False)

    full_val = pd.read_csv(val_manifest)
    n_val = min(500, len(full_val))
    smoke_val_path = run_dir / "smoke_val_manifest.csv"
    full_val.sample(n=n_val, random_state=42).to_csv(smoke_val_path, index=False)

    train_ds = IsignDataset(smoke_train_path, tokenizer)
    val_ds = IsignDataset(smoke_val_path, tokenizer)
    collator = Phase3Collator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=C.BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=C.BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    model = Phase3Translator(
        tokenizer.vocab_size,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    )
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        run_dir=run_dir,
        config=TrainerConfig(max_epochs=C.SMOKE_TEST_EPOCHS),
        device=settings.device,
    )

    losses = []
    for epoch in range(C.SMOKE_TEST_EPOCHS):
        trainer.epoch = epoch
        avg_loss = trainer.train_epoch()
        losses.append(avg_loss)
        logger.info(
            f"[smoke test] epoch {epoch + 1}/{C.SMOKE_TEST_EPOCHS} avg_loss={avg_loss:.4f}"
        )

    ckpt_path = run_dir / "checkpoints" / "smoke_test_final.pt"
    trainer.save_checkpoint(ckpt_path)

    from backend.phase3.evaluation.evaluator import evaluate

    eval_dir = run_dir / "smoke_eval"
    report = evaluate(
        model, tokenizer, val_loader, settings.device, eval_dir, max_length=32
    )

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_curve(
        losses,
        "Smoke test training loss",
        "epoch",
        "loss",
        plots_dir / "smoke_test_loss_curve.png",
    )

    result = {
        "losses_per_epoch": losses,
        "loss_decreased": losses[-1] < losses[0],
        "no_nan_in_losses": all(not (l != l) for l in losses),  # NaN != NaN
        "bleu4": report.bleu4,
        "bleu4_positive": report.bleu4 > 0,
        "checkpoint_path": str(ckpt_path),
    }
    logger.info(f"Smoke test result: {result}")
    (run_dir / "smoke_test_result.json").write_text(
        json.dumps(result, indent=2, default=str)
    )

    if not result["loss_decreased"] or not result["no_nan_in_losses"]:
        raise RuntimeError(f"Smoke test failed acceptance criteria: {result}")

    return result


def _plot_curve(values, title, xlabel, ylabel, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(values) + 1), values, marker="o", color="#5B8DEF")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    fig.savefig(str(out_path).replace(".png", ".svg"))
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────
# Stage 07 — full training (implemented; run by the user, not automatically)
# ─────────────────────────────────────────────────────────────────────────
def stage07_full_training(
    run_dir: Path, force: bool = False, resume: bool = False
) -> dict:
    tokenizer = Phase3Tokenizer()
    collator = Phase3Collator(tokenizer.pad_token_id)
    train_ds = IsignDataset(settings.manifest_dir / "manifest_train.csv", tokenizer)
    val_ds = IsignDataset(settings.manifest_dir / "manifest_val.csv", tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=C.BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=C.BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
    )

    model = Phase3Translator(
        tokenizer.vocab_size,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    )
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        run_dir=run_dir,
        config=TrainerConfig(
            max_epochs=C.MAX_EPOCHS, early_stopping_patience=C.EARLY_STOPPING_PATIENCE
        ),
        device=settings.device,
    )

    last_ckpt = run_dir / "checkpoints" / "last.pt"
    best_ckpt = run_dir / "checkpoints" / "best_isign.pt"
    start_epoch = 0
    if resume and last_ckpt.exists():
        trainer.load_checkpoint(last_ckpt)
        start_epoch = trainer.epoch + 1

    from backend.phase3.evaluation.evaluator import evaluate

    history = {"train_loss": [], "val_bleu4": []}
    for epoch in range(start_epoch, C.MAX_EPOCHS):
        trainer.epoch = epoch
        train_loss = trainer.train_epoch()
        history["train_loss"].append(train_loss)

        report = evaluate(
            model,
            tokenizer,
            val_loader,
            settings.device,
            run_dir / "eval" / f"epoch_{epoch}",
        )
        history["val_bleu4"].append(report.bleu4)
        logger.info(
            f"[full training] epoch={epoch} train_loss={train_loss:.4f} val_bleu4={report.bleu4:.2f}"
        )

        trainer.save_checkpoint(last_ckpt)
        if report.bleu4 > trainer.best_val_bleu4:
            trainer.best_val_bleu4 = report.bleu4
            trainer.save_checkpoint(best_ckpt)
            trainer.epochs_without_improvement = 0
        else:
            trainer.epochs_without_improvement += 1

        if trainer.epochs_without_improvement >= C.EARLY_STOPPING_PATIENCE:
            logger.info(
                f"Early stopping at epoch {epoch} (patience={C.EARLY_STOPPING_PATIENCE})"
            )
            break

    (run_dir / "full_training_history.json").write_text(json.dumps(history, indent=2))
    return {
        "history": history,
        "best_val_bleu4": trainer.best_val_bleu4,
        "best_checkpoint": str(best_ckpt),
    }


# ─────────────────────────────────────────────────────────────────────────
# Stage 08 — test evaluation
# ─────────────────────────────────────────────────────────────────────────
def stage08_evaluation(
    run_dir: Path, checkpoint_path: Path, force: bool = False
) -> dict:
    from backend.phase3.evaluation.evaluator import evaluate

    tokenizer = Phase3Tokenizer()
    collator = Phase3Collator(tokenizer.pad_token_id)
    test_ds = IsignDataset(settings.manifest_dir / "manifest_test.csv", tokenizer)
    test_loader = DataLoader(
        test_ds,
        batch_size=C.BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
    )

    model = Phase3Translator(
        tokenizer.vocab_size,
        tokenizer.pad_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    )
    state = torch.load(
        checkpoint_path, map_location=settings.device, weights_only=False
    )
    model.load_state_dict(state["model_state_dict"])
    model = model.to(settings.device)

    report = evaluate(
        model, tokenizer, test_loader, settings.device, run_dir / "test_eval"
    )
    logger.info(f"Stage 08 test evaluation: {report}")
    return report.__dict__


# ─────────────────────────────────────────────────────────────────────────
# Stage 09 — multilingual translation + TTS validation
# ─────────────────────────────────────────────────────────────────────────
def stage09_multilingual(run_dir: Path, force: bool = False) -> dict:
    from backend.phase3.multilingual.translator import MultilingualTranslator
    from backend.phase3.multilingual.tts import synthesize

    sample_text = "I want water."
    translator = MultilingualTranslator(device="cpu")
    results = {}
    for lang in C.SUPPORTED_LANGUAGES:
        entry = {"translation_ok": False, "tts_ok": False, "error": None}
        try:
            translated = translator.translate(sample_text, lang)
            entry["translation_ok"] = True
            entry["translated_text"] = translated
            audio = synthesize(translated, lang)
            entry["tts_ok"] = len(audio) > 0
        except Exception as e:
            entry["error"] = str(e)
            logger.error(f"Multilingual validation failed for lang={lang}: {e}")
        results[lang] = entry

    (run_dir / "multilingual_report.json").write_text(json.dumps(results, indent=2))
    logger.info(f"Multilingual validation: {results}")
    return results


# ─────────────────────────────────────────────────────────────────────────
# Stage 10 — documentation + final report
# ─────────────────────────────────────────────────────────────────────────
def stage10_documentation(run_dir: Path, force: bool = False) -> dict:
    report_path = run_dir / "reports" / "final_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"# Phase 3 run report — {run_dir.name}\n\nSee state.json and per-stage JSON artifacts in this directory.\n"
    )
    return {"report_path": str(report_path)}
