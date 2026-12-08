"""Translation-quality evaluation: BLEU-1..4, ROUGE-L, WER, generation statistics.

Deliberately does NOT report "accuracy" as a primary metric — token/sentence
accuracy is not a meaningful measure of open-vocabulary sequence translation
quality. If a diagnostic accuracy number is ever wanted, it must be reported
alongside BLEU/ROUGE/WER, never in place of them (see docs/phases/PHASE_3.md).
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer
import torch
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from torch.utils.data import DataLoader

from backend.core.logger import get_logger
from backend.phase3.constants import MAX_GENERATION_LENGTH
from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.evaluation.beam_search import beam_search_generate
from backend.phase3.models.translator import Phase3Translator

logger = get_logger(__name__)


@dataclass
class EvaluationReport:
    num_samples: int
    bleu1: float
    bleu2: float
    bleu3: float
    bleu4: float
    rouge_l: float
    wer: float
    avg_output_length: float
    eos_completion_rate: float
    max_length_hit_rate: float


def bleu_by_order(hyps: list[str], refs: list[str]) -> dict[int, float]:
    """Corpus BLEU-1..4 (cumulative n-gram order, standard brevity penalty)."""
    return {
        k: BLEU(max_ngram_order=k).corpus_score(hyps, [refs]).score
        for k in (1, 2, 3, 4)
    }


def evaluate(
    model: Phase3Translator,
    tokenizer: Phase3Tokenizer,
    loader: DataLoader,
    device: str,
    out_dir: Path,
    max_length: int = MAX_GENERATION_LENGTH,
) -> EvaluationReport:
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    hyps: list[str] = []
    refs: list[str] = []
    output_lengths: list[int] = []
    eos_hits = 0
    max_len_hits = 0
    rows = []

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    with torch.no_grad():
        for batch in loader:
            body = batch["body"].to(device)
            body_valid = batch["body_valid"].to(device)
            hands = batch["hands"].to(device)
            hands_valid = batch["hands_valid"].to(device)
            face = batch["face"].to(device)
            face_valid = batch["face_valid"].to(device)
            src_pad = batch["src_key_padding_mask"].to(device)

            sequences = beam_search_generate(
                model,
                body,
                body_valid,
                hands,
                hands_valid,
                face,
                face_valid,
                src_pad,
                max_length=max_length,
            )
            target_ids = batch["target_ids"]
            target_lengths = batch["target_lengths"]

            for i, seq in enumerate(sequences):
                hyp_text = tokenizer.decode(seq)
                ref_len = target_lengths[i].item()
                ref_text = tokenizer.decode(target_ids[i, :ref_len].tolist())

                hyps.append(hyp_text)
                refs.append(ref_text)
                output_lengths.append(len(seq))
                if tokenizer.eos_token_id in seq:
                    eos_hits += 1
                if len(seq) >= max_length:
                    max_len_hits += 1
                rows.append(
                    {
                        "uid": batch["uid"][i],
                        "reference": ref_text,
                        "prediction": hyp_text,
                    }
                )

    n = len(hyps)
    bleu_scores = bleu_by_order(hyps, refs)

    rouge_l_scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
    rouge_l = sum(rouge_l_scores) / max(len(rouge_l_scores), 1)

    wer = jiwer.wer(refs, hyps) if n > 0 else float("nan")

    report = EvaluationReport(
        num_samples=n,
        bleu1=bleu_scores[1],
        bleu2=bleu_scores[2],
        bleu3=bleu_scores[3],
        bleu4=bleu_scores[4],
        rouge_l=rouge_l,
        wer=wer,
        avg_output_length=sum(output_lengths) / max(n, 1),
        eos_completion_rate=eos_hits / max(n, 1),
        max_length_hit_rate=max_len_hits / max(n, 1),
    )

    with open(out_dir / "report.json", "w") as f:
        json.dump(asdict(report), f, indent=2)
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["uid", "reference", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Evaluation complete: {report}")
    return report
