# Phase 3 — iSign Pose-to-English Translation + Multilingual TTS

**Status:** 🟡 In progress — data preparation complete, model swap to pretrained T5-small pending
**Implementation date:** 2026-09-25 (initial pipeline) · 2026-11-30 (data preparation milestone)
**Dataset extraction:** ✅ COMPLETED (2026-10-09) — 127,237/127,237 `.pose` files on `D:`, verified
**Data audit + cleaning:** ✅ COMPLETED (2026-11-30) — full-corpus per-file scan, cleaned manifests built (see §3)
**Model swap to T5-small:** ⬜ PLANNED (decided 2026-11-30, not yet implemented — see §10)
**Full training:** ⬜ PLANNED (not yet started — long-running, user-initiated)
**Evaluation:** ⬜ PLANNED (blocked on full training)
**Multilingual/TTS validation:** ⬜ PLANNED (blocked on network access to download translation models)

This document describes what has actually been built and what has actually
run, distinguished explicitly as **PLANNED**, **RUNNING**, **COMPLETED**, or
**FAILED**. Nothing below claims a result that has not been produced by a
real run.

---

## 1. Executive summary

Phase 3 replaces Phase 1/2's isolated-sign CNN+BiLSTM classifier with a
sequence-to-sequence pipeline that translates full ISL *sentences* (as
continuous pose sequences from the iSign v1.1 corpus) into English text,
then into five further languages via MarianMT/NLLB, then into speech via
gTTS. Phase 1 and Phase 2 code and artifacts are untouched — Phase 3 is
entirely new code under `backend/phase3/`.

```
iSign pose sequence -> Transformer encoder-decoder -> English text
                     -> MarianMT / NLLB              -> target-language text
                     -> gTTS                          -> speech (MP3)
```

## 2. Problem definition

Given a variable-length sequence of body/hand/face pose landmarks for one
signed sentence, produce the English sentence it represents. This is an
open-vocabulary sequence-to-sequence translation problem, not a fixed-class
classification problem (that was Phase 1/2's isolated-sign task).

## 3. Dataset

**iSign v1.1** ([Dataset/ISign](../../../Datasets/ISign)):

- `iSign_v1.1.csv`: 127,237 rows of `uid,text`. **COMPLETED** — verified by
  direct inspection (`pandas.read_csv`, shape confirmed).
- Pose archive: `iSign-poses_v1.1_part_a{a,b,c,d}`, a single ~170 GB zip
  split into four raw byte chunks (`split`-style, not independent zips —
  verified by manually parsing the ZIP local file header at the start of
  `part_aa`, which decoded to a directory entry, not a complete central
  directory). Each `.pose` file is DEFLATE-compressed inside the archive
  (~1.6x expansion on decompression, verified on a real sample:
  692,719 -> 1,083,867 bytes).
- One CSV row = one `uid` = one independent `.pose` file = one English
  text target. Per project rules, samples are **never** reconstructed into
  videos and sequential UIDs are **never** concatenated.

### Extraction status: ✅ COMPLETED (2026-10-09)

The raw split-zip parts were copied to the external "My Passport" drive
(`D:\Isign data\raw`) and extracted with `archive_extractor.py` to
`D:\Isign data\extracted\poses`. The run was interrupted once and resumed
cleanly (per-file size-match skip). Verification before any deletion: the
extracted file set matches the CSV uid set exactly (127,237 present, 0
missing, 0 extra), 0 zero-byte files, a random sample parsed with
`pose_format` with 0 failures, and the full-corpus scan below parsed all
127,237 files with 0 errors. Only after that were the raw archive parts
deleted from both `C:` and `D:`; the CSV and the extracted `.pose` files
(247 GB) remain. `Phase3Settings.isign_dir`, `isign_csv` and
`data_disk_root` now default to `D:\Isign data\...` permanently (no
environment override needed). The extracted `.pose` files on `D:` are now
the only copy of the pose corpus — the source archives no longer exist
locally.

#### History: first attempt (2026-09-25/26)

A first extraction attempt targeted the external "My Passport" drive (D:)
and reached ~96/170 GB before the drive dropped the connection mid-write
(`PermissionError`, then Windows reported "The device is not ready" even
at the drive root; by the next check the drive letter was gone entirely —
`Get-Volume`/`Get-PSDrive` reported no such drive). This is a hardware/USB
failure, not a code defect, and the drive is currently being replaced.

This forced a redesign that turned out to be a real improvement. The
original plan was to concatenate the four split archive parts into one
~170 GB zip (needed because ZIP64 central-directory metadata only exists
once they're joined) and then extract ~266 GB of `.pose` files from it —
requiring ~436 GB of free space at peak. With D: gone, extraction has to
target the primary disk (356 GB free as of 2026-09-26, after the user
freed space by confirming Phase 1/2's raw datasets — INCLUDE, CISLR,
ISLTranslate, ~55 GB combined — are not read anywhere in Phase 3), which
cannot fit both a concatenated copy and the extracted output at once.

`backend/phase3/data/archive_extractor.py` now reads the four split parts
**directly**, without ever writing a concatenated copy: `MultiPartReader`
presents them as one seekable, read-only file-like object, so
`zipfile.ZipFile` can parse the ZIP64 central directory and extract members
straight from the parts. Peak disk usage drops to just the ~266 GB of
extracted output. This is covered by 9 new tests
(`tests/test_archive_extractor.py`), including a full round-trip test that
builds a real zip, splits it into three arbitrary-boundary chunks, and
verifies `zipfile` reads it correctly through `MultiPartReader` — all
passing (see §23).

Per explicit project instruction, this code only ever *creates* new files
under the extraction target; it never moves, renames, or deletes the
original archive parts — that decision is left entirely to the user.
Extraction itself is paused (not run) until a replacement drive is
available, at which point `python scripts/one_run.py --stage01` picks up
where it left off (per-file resumable: already-extracted `.pose` files are
skipped by size match). *(Superseded: extraction was completed on
2026-10-09 once the drive was available again, using exactly this
resumable path.)*

### Train/val/test split

Built by `backend/phase3/data/manifest_builder.py`. Because many UIDs share
a source video/document (e.g. `FyPkQyJWsjs--0` .. `FyPkQyJWsjs--159` are 154
consecutive sentences from one source), the split is made at the **source
group** level (UID with its trailing `-N`/`--N` index stripped), not the
row level, so no source ever appears in more than one split. Fixed seed
(42), 90/5/5 group split. **Verified on the real corpus (2026-10-10):**
6,378 groups → 5,740 / 318 / 320 groups and 115,228 / 5,780 / 6,229 rows
for train / val / test, with **0 groups shared** between any two splits.
A softer effect remains: 287 val rows (5.0%) and 168 test rows (2.7%) have
text that also appears verbatim in train (a different source group signing
the same sentence), so val/test scores are mildly optimistic relative to a
fully novel-sentence benchmark.

### Data pipeline (as built and run)

```mermaid
flowchart TD
    subgraph Extraction
        A["Raw split-zip parts: 4 pose + 2 video, 213 GB"] --> B["archive_extractor: MultiPartReader streams the ZIP64 archive, resumable"]
        B --> C["127,237 .pose files, 247 GB, one per uid"]
    end
    subgraph Manifest
        D["iSign_v1.1.csv: 127,237 rows of uid,text"] --> E["manifest_builder: group-level 90/5/5 split, seed 42"]
        C --> E
        E --> F["manifest_train/val/test.csv: 115,228 / 5,780 / 6,229 rows, 0 group leakage"]
    end
    subgraph Cleaning
        F --> G["pose_stats: one read per file, resumable, file_stats.csv with 127,237 rows x 12 columns"]
        G --> H["clean_manifest: drop empty text, recordings with all_valid_frac below 0.5, and train clips over 500 downsampled frames"]
        H --> I["manifest_train/val/test_clean.csv: 112,790 / 5,676 / 6,114 rows plus removed_rows.csv with a reason per row"]
    end
    I --> K["IsignDataset, PosePreprocessor, Phase3Collator (existing, unchanged)"]
```

### Data audit (measured, 2026-10-09 to 2026-11-30)

Scope of each number is stated explicitly: **full corpus** = all 127,237
files; **sample** = random sample (size given), not the whole corpus.

| Item | Result | Scope |
|---|---|---|
| Parse errors | 0 | full corpus |
| Files with more than one detected person | 0 (so the hard-fail in `load_raw` never triggers) | full corpus |
| Source fps values | 25, 29, 30 (resampling to 25 is required, not optional) | 3,000-file sample |
| Source frames per clip | mean 209, median 183, p95 437, max 2,370 | full corpus |
| Frames per clip after 25 fps resample + 2x downsample, cleaned rows | median 84, p95 196, p99 276, p99.9 474, max 883 | full corpus |
| Empty target texts | 391 (388 + 3 also bad recordings) | full corpus |
| Exact-duplicate texts | 4,305 | full corpus |
| Target length, GPT-2 tokenizer | mean 15.4, p95 27, max 92 tokens; 12 of 126,846 texts exceed 64 | full corpus |
| Bad recordings (fewer than half of landmarks usable) | 2,137 by the looser `confidence > 0` rule; 2,182 by the `confidence >= 0.5` rule used for cleaning | full corpus |
| Valid-landmark fraction by modality | body 70.5% mean (tightly 69-76%), hands 91.8%, face 98.3% | 6,000-file sample |
| Modality that fails worst in low-quality files | face in 74 of 101, hands 21, body 6 | 6,000-file sample |
| Correlation of word count with frame count | 0.495 | 3,000-file sample |
| Image dimensions | hundreds of distinct sizes (166x194 to 792x720), so only relative coordinates are meaningful | 3,000-file sample |

Body validity sits near 70% on almost every file. That is a systematic
property of the body channel (it includes `POSE_WORLD_LANDMARKS`), not
random occlusion, so body confidence is deliberately **not** used as an
exclusion criterion. Cleaning is driven by the overall valid fraction,
where face tracking failure is the dominant cause.

### Cleaning policy and length cutoff (both implemented)

- **Implemented** — `backend/phase3/data/pose_stats.py` and
  `backend/phase3/data/clean_manifest.py`. `pose_stats` records per-file
  frame counts, fps and landmark validity (overall and per modality) to
  `file_stats.csv`; its resample/downsample length formulas were checked
  against the real `PosePreprocessor` on 60 files with 0 mismatches.
  `clean_manifest` removes rows with empty text, `all_valid_frac < 0.5`
  (`BAD_RECORDING_MIN_VALID_FRAC`), and **training** clips longer than
  `TRAIN_MAX_SRC_LENGTH = 500` downsampled frames, and writes
  `manifest_{split}_clean.csv` (with a `src_length` column),
  `removed_rows.csv` (every removed uid with its reason: `empty_text`,
  `bad_recording`, `over_length_cutoff`, or a `+` combination) and
  `clean_summary.json`. Splits are inherited, so removal cannot introduce
  group leakage. The raw data and original manifests are never modified.
- **Result** — 2,657 rows removed (388 empty text only, 2,179 bad
  recording only, 3 both, 87 over-length train clips); 124,580 kept:
  **112,790 train / 5,676 val / 6,114 test**.
- **Long clips are not split.** Each row pairs one clip with one full
  sentence and the corpus has no word-level timestamps, so cutting a clip
  would leave a partial signing paired with the full sentence and teach the
  model to invent words. Only whole clips are dropped, and only from the
  training split (87 clips, 0.08% of cleaned train). Validation and test
  keep every clip that passes the quality filters (their longest are 647
  and 720 frames), so reported scores are not flattered by the cutoff.
  Length-bucketed batching for the remaining long tail is still to be
  built. Whether 500 frames fits in the 8.6 GB GPU has **not** been
  measured; if the first run runs out of memory the cutoff is lowered (400
  would drop 209 train clips).

## 4. Data format (verified against a real file)

```python
Pose.header.components = [
    POSE_LANDMARKS (33 pts), FACE_LANDMARKS (468 pts),
    LEFT_HAND_LANDMARKS (21 pts), RIGHT_HAND_LANDMARKS (21 pts),
    POSE_WORLD_LANDMARKS (33 pts),
]  # 576 points total, format XYZC
pose.body.data.shape        # (T, 1, 576, 3)  numpy.ma.MaskedArray
pose.body.confidence.shape  # (T, 1, 576)
pose.body.fps               # 25 (verified on sample; general code still
                             #     resamples if a file's fps differs)
```

Component slices are computed **from the header actually read from each
file** (`get_component_slices()`), never assumed as fixed offsets.

## 5. Segment-level training formulation

Each manifest row is treated as one independent training example: one
`.pose` file -> one English sentence. No temporal stitching across rows, no
cropping to a fixed frame count — the collator dynamically pads each batch
to its own longest sample.

## 6. Input representation

| Modality | Points | Coord dim | Validity dim |
|---|---|---|---|
| Body (`POSE_LANDMARKS` + `POSE_WORLD_LANDMARKS`) | 66 | 198 | 66 |
| Hands (`LEFT_HAND_LANDMARKS` + `RIGHT_HAND_LANDMARKS`) | 42 | 126 | 42 |
| Face (68-point subset of `FACE_LANDMARKS`) | 68 | 204 | 68 |

## 7. Face landmark selection

Exactly the 68 indices specified in `backend/phase3/constants.py`
(`FACE_LANDMARK_INDICES`, flattened as eyes -> eyebrows -> nose -> lips ->
jaw). Enforced by assertions at import time and by
`backend/phase3/tests/test_constants.py`: 68 unique indices, all in
`[0, 467]`, none of the iris landmarks `468`-`477`.

## 8. Preprocessing (`backend/phase3/data/preprocessor.py`)

![Preprocessing pipeline](../diagrams/03_preprocessing_pipeline.svg)

1. **Extract named components** — by name from the file's own header.
2. **FPS normalization** — linear interpolation of coordinates *and*
   confidence to 25 FPS (identity when source is already 25 FPS, the common
   case observed).
3. **Confidence/validity mask** — `confidence >= 0.5`.
4. **Spatial reference** — per-frame shoulder midpoint (landmarks 11, 12).
   Image-space reference/scale is shared across body-image, hands, and
   face; world-space reference/scale (from `POSE_WORLD_LANDMARKS`) is
   computed separately and applied only to the world-space body channel —
   image and world coordinates are never mixed. Degenerate frames
   (missing shoulder, or scale `< 1e-6`) are forward-filled then
   back-filled from the nearest valid frame.
5. **Spatial normalization** — `(point - ref) / scale`.
6. **Confidence masking** — invalid points zeroed; the validity mask is
   carried forward as a *separate* tensor into the model (never discarded).
7. **Temporal downsampling** — factor 2, mask-aware pooling: both frames
   valid -> average; one valid -> use it; neither valid -> zero. Odd-length
   sequences keep their final real frame verbatim rather than averaging it
   against a synthetic zero frame (`T=101 -> 51`, verified by test).

## 9. Modality encoders + fusion

![Modality architecture](../diagrams/04_modality_architecture.svg)

Each modality: `Linear(coord_dim -> 128) + Linear(valid_dim -> 128)` (summed,
not concatenated — a documented design choice so validity acts as an
additive prior rather than doubling dimensionality) -> `LayerNorm` ->
`Dropout(0.1)`. Modality dropout (training only, p=0.1, drops exactly one
of {body, hands, face} per sample, never zero and never more than one) is
applied before fusion. Fusion: `concat(384) -> Linear(384 -> 256) ->
LayerNorm -> Dropout(0.1)`.

## 10. Transformer

> **Direction change (decided 2026-11-30, PLANNED — not implemented).**
> The first training experiment will replace the from-scratch 6+4-layer
> Transformer and the GPT-2 tokenizer described in §10-§12 with a
> pretrained **T5-small** (`T5ForConditionalGeneration`, hidden size 512,
> its own SentencePiece tokenizer) fed by a new pose adapter
> (384 → 512, trained jointly with T5, not frozen). T5-base is a later
> comparison; optional facial blendshapes are out of scope for now. The
> modality encoders, fusion, preprocessing, dataset, collator and the data
> pipeline in §3 stay as they are. Until the swap lands, §10-§13 describe
> the code that exists today. Target-length statistics in §3 were measured
> with the GPT-2 tokenizer and must be re-measured with T5's tokenizer.

![Encoder-decoder](../diagrams/05_transformer_encoder_decoder.svg)

Fixed sinusoidal positional encoding (dynamically extends its buffer for
sequences longer than initially allocated — never truncates). 6-layer
encoder / 4-layer decoder, `d_model=256`, `nhead=8` (`head_dim=32`),
`dim_feedforward=1024`, `dropout=0.1`, `activation=relu`, `norm_first=True`.
Decoder uses causal self-attention + encoder-decoder cross-attention, both
respecting padding masks.

## 11. Tokenizer

`GPT2TokenizerFast` (BPE). GPT-2 ships with only an EOS token
(`<|endoftext|>`, id `50256`), which also serves as BOS and UNK; a `<pad>`
token was added (id `50257`), so `vocab_size = 50258` — all IDs resolved
**dynamically** off the tokenizer, never hardcoded (verified: real run,
§16). The model's token embedding and output projection are resized to
match. Targets over 64 tokens follow an explicit, configurable policy
(`TRUNCATE` / `DROP` / `ERROR`); the default (`TRUNCATE`) always logs the
event — it is never silent.

## 12. Training strategy

![Training pipeline](../diagrams/06_training_pipeline.svg)

AdamW (`lr` driven by the scheduler, `betas=(0.9, 0.98)`, `eps=1e-9`,
`weight_decay=0.01`). LR schedule: linear warmup to `1e-4` over 4000
*optimizer* steps, then `1e-4 * sqrt(4000/step)` — deliberately not the
literal Vaswani formula, so `1e-4` is an actual peak, not a side effect of
`d_model`. `scheduler.step()` fires once per optimizer update (i.e. once
per 4 micro-batches under gradient accumulation), never once per
micro-batch — verified by test. Batch size 8, gradient accumulation 4
(effective batch 32), FP16 mixed precision (`torch.amp.autocast` /
`torch.amp.GradScaler`, the modern API for torch 2.5.1), gradient
checkpointing (encoder and decoder each wrapped in
`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`), gradient
clipping at norm 1.0, label smoothing 0.1.

## 13. Checkpointing

`Trainer.save_checkpoint()` persists model/optimizer/scheduler/scaler
state, epoch, global step, best validation BLEU-4, the full architecture
and tokenizer fingerprint, and Python/NumPy/Torch/CUDA random state.
`load_checkpoint()` refuses (raises `HardStopError`) to load a checkpoint
whose vocab size, `d_model`/layer counts, or tokenizer special-token IDs
don't match the current model — verified by test
(`test_checkpoint_rejects_incompatible_vocab`).

## 14. Resume strategy

![State machine](../diagrams/07_resume_state_machine.svg)

`scripts/one_run.py` persists `PENDING/RUNNING/COMPLETED/FAILED` per stage
to `runs/phase3/{run_id}/state.json`. A stage marked `COMPLETED` is only
skipped after its expected artifacts are re-verified to exist; if
verification fails it is re-run rather than trusted blindly. A `FAILED`
stage stops the entire pipeline — no later stage runs until it is fixed.
Stage 07 (full training) separately checkpoints every epoch (`last.pt`) so
`--stage07 --resume` continues from the last completed epoch, not from
scratch.

## 15. GPU strategy

`Phase3Settings.device` auto-detects CUDA (`torch.cuda.is_available()`).
**Environment:** training and any CUDA work must run in the `ml_cuda` conda
environment (torch 2.5.1 with CUDA; RTX 4060 Laptop GPU, 8.6 GB VRAM). The
`base` environment has a CPU-only torch build, so under `base` the device
auto-detection returns `cpu` — this overrides the "always activate `base`"
step in `MDs/RULES.md` §1 for Phase 3 training. `Trainer.__init__` **hard-stops** (`HardStopError`) if CUDA is unavailable
— training is never silently downgraded to CPU (verified by test
`test_trainer_hard_stops_without_cuda`). Lighter stages (tokenizer
construction, manifest building, archive extraction) run on CPU, which is
appropriate for I/O-bound or non-GPU work.

## 16. Memory strategy

`IsignDataset` opens and preprocesses exactly one `.pose` file per
`__getitem__` — the corpus is never bulk-loaded. `Phase3Collator` pads
each batch to that batch's own longest sample, never to a global dataset
maximum. The 247 GB extracted pose corpus was written incrementally
(`backend/phase3/data/archive_extractor.py` reads the split archive parts
directly via `MultiPartReader`, never materializing a ~170 GB concatenated
intermediate copy — see §3) and lives on the external `D:` drive
(`D:\Isign data\extracted`); the location is a single config value
(`Phase3Settings.data_disk_root`) and can be pointed at another disk
without any other code change. The primary disk has about 377 GB free, so
an internal copy of the corpus would fit if the external drive proves
unreliable (see §24).
`Trainer` logs RAM (`psutil`) and VRAM
(`torch.cuda.memory_allocated/reserved`) periodically during training and
on any hard-stop, and treats CUDA OOM as a hard stop with a full error
dump (stage, batch shapes, memory, traceback, config) — never a silent
batch-size reduction or CPU fallback.

## 17. Evaluation

![Evaluation pipeline](../diagrams/08_evaluation_pipeline.svg)

`backend/phase3/evaluation/evaluator.py` computes BLEU-1/2/3/4
(`sacrebleu`), ROUGE-L (`rouge_score`), WER (`jiwer`), average generated
length, EOS-completion rate, and max-length hit rate — deliberately no
"accuracy" metric, since token/sentence accuracy is not a meaningful
primary measure of open-vocabulary translation quality. Generation uses
beam search (beam=4, length_penalty=1.0, max_length=64).

## 18. Multilingual architecture

![Multilingual pipeline](../diagrams/09_multilingual_pipeline.svg)

English needs no translation model. Dutch/Hindi/Spanish/French/German use
`Helsinki-NLP/opus-mt-en-{nl,hi,es,fr,de}`; Marathi has no dedicated
Helsinki-NLP `en->mr` model, so it falls back to `facebook/nllb-200-
distilled-600M` (FLORES code `mar_Deva`). Models are lazy-loaded on first
use and cached per-process — never reloaded per call. TTS via `gTTS`.

## 19. Inference

![End-to-end system](../diagrams/10_end_to_end_system.svg)

`backend/phase3/inference/session.py` + `pipeline.py` implement
START/STOP-session -> preprocessing -> encode -> beam-search decode ->
translate -> synthesize, measuring and reporting per-stage latency
(preprocessing/encoder/decoder/translation/TTS/total). **"Real-time" is
never claimed without a measurement** — no latency numbers exist yet
because Stage 06+ has not been run to completion (blocked on dataset
extraction). Automatic sentence-boundary detection is explicitly out of
scope. Live webcam -> pose capture is *not* implemented in this phase —
`Session.stop()` takes an already-captured `.pose` file (a recording, or a
future capture bridge); Phase 1's MediaPipe extractor produces a different,
flattened 130-value format for the isolated-sign classifier and is not
reused here.

## 20. Model parameter count — COMPLETED (measured)

**34,925,394 parameters** (`Phase3Translator`, real tokenizer vocab_size=
50,258, measured via `python scripts/one_run.py --stage05`, 2026-09-25).

## 21. Pre-training validation — COMPLETED

Stage 05's synthetic-data checks (spec §21) all passed on real hardware
(RTX 4060 Laptop GPU, CUDA 12.1, FP16 autocast):
`output_shape_correct=True, no_nan=True, no_inf=True, gradients_flow=True`.
The full automated test suite (`backend/phase3/tests/`, 69 tests) also
passes — see §23.

## 22. Actual training results

**None yet.** The pose corpus is now extracted, audited and cleaned (§3),
but no training has run: Stage 06 (5,000-sample smoke test) and Stage 07
(full training) are waiting on the T5-small swap (§10). No loss curves,
BLEU scores, or generated examples exist. This section will be updated with
real numbers, not placeholders, once those stages complete.

## 23. Experiment history

| Date | Event | Result |
|---|---|---|
| 2026-09-25 | `.pose` file format inspection (manual header parse of the split zip) | Confirmed: 5 named components, 576 total points, fps=25 |
| 2026-09-25 | `pytest backend/phase3/tests/ -v` | **69/69 passed** |
| 2026-09-25 | Stage 04 (tokenizer) | vocab_size=50258, 1 special token added |
| 2026-09-25 | Stage 05 (model construction + validation) | 34,925,394 params; all synthetic-data checks passed on CUDA+FP16 |
| 2026-09-25 | Stage 01/02 (archive extraction, attempt 1, targeting D:) | **FAILED** — external drive disconnected at ~96/170 GB |
| 2026-09-26 | D: confirmed fully gone (`Get-Volume`/`Get-PSDrive` report no such drive) | Extraction target redesigned around the primary disk |
| 2026-09-26 | `archive_extractor.py` rewritten: `MultiPartReader` reads the split parts directly, no concatenated copy | `pytest backend/phase3/tests/ -v` — **78/78 passed** (9 new tests, incl. a full zip-split-and-reassemble round trip) |
| 2026-09-26 | Extraction paused by user decision, pending a replacement external drive | Superseded by the 2026-10-09 run below |
| 2026-10-09 | Raw archives copied to `D:\Isign data\raw`, then extracted with `archive_extractor.py` (one unexplained process death at 18,000 files, resumed) | **127,237/127,237 `.pose` files**, 0 zero-byte, 0 missing/extra vs the CSV |
| 2026-10-09 | Raw archive parts deleted from `C:` and `D:` after verification | CSV and extracted poses kept |
| 2026-10-09/10 | Full-corpus scan (every file parsed) and sampled per-modality scan | 0 parse errors, 0 multi-person, 2,137 low-confidence files; body ~70% / hands ~92% / face ~98% valid (6,000-file sample) |
| 2026-10-10 | `manifest_builder.build_manifest()` run on the extracted corpus | 115,228 / 5,780 / 6,229 rows; 0 groups shared across splits |
| 2026-11-30 | `pose_stats` per-file scan (3 sessions: stopped by user, then the external drive disconnected, then completed) | `file_stats.csv`, 127,237 unique rows, 0 empty cells |
| 2026-11-30 | `clean_manifest` run (quality filters, then the 500-frame training-only cutoff) | 124,580 rows kept (112,790 / 5,676 / 6,114); 2,657 removed incl. 87 over-length train clips |
| 2026-11-30 | `pytest backend/phase3/tests` under `ml_cuda` | **96/96 passed** (78 existing + 18 new for `pose_stats` and `clean_manifest`) |

## 24. Known failures

- External data-disk ("My Passport", `D:`) dropped its connection during
  the pose-archive concatenation (`PermissionError`, then Windows reported
  "The device is not ready" even for the drive root for several seconds;
  by the next check the drive letter no longer existed at all). This is a
  hardware/USB-connection issue outside this codebase's control; the drive
  is being replaced. A related code defect was found and fixed during
  this: `Phase3Settings.ensure_dirs()` originally tried to create the
  data-disk directories unconditionally at import time, which broke
  *every* Phase 3 import (including tokenizer/model code with no dataset
  dependency) whenever the data disk was unavailable. Fixed to treat
  data-disk directories as
  best-effort (logged warning, not a hard import-time failure); only the
  primary-disk run/checkpoint/diagram directories are still required.
- **Second external-drive disconnect (2026-11-30).** During the `pose_stats`
  scan hand-off the "My Passport" drive disappeared from Windows (only the
  internal disk was listed). After it was reconnected, all 127,237 pose
  files, the manifests and the 20,931 rows already scanned were verified
  intact. A scan restart attempted while the drive was absent never ran
  (its log file lived on `D:`), yet the background wrapper reported exit
  code 0 and the scan was wrongly reported as finished. Lesson recorded:
  after any background run, verify the output artifact (row count, unique
  uids) rather than trusting the exit status. `pose_stats` appends as it
  goes and resumes by skipping uids already in `file_stats.csv`, so
  interruptions cost nothing.
- One extraction process died without a traceback at 18,000 files on
  2026-10-09 (no crash dump, antivirus log entry or disk error found; cause
  not established). Resuming skipped the 19,746 completed files and finished.

## 25. Final metrics

Not available — see §22.

## 26. Final architecture diagram

![Complete Phase 3 architecture](../diagrams/01_phase3_architecture.svg)

See `docs/diagrams/` for all ten rendered diagrams (`.mmd` source + `.svg`
+ `.png`): architecture, data loading, preprocessing, modality encoders,
transformer, training, resume state machine, evaluation, multilingual, and
the full end-to-end system.

## 27. Limitations

- Full corpus training has not run; all architecture/pipeline correctness
  claims above are backed by unit tests and synthetic-data validation, not
  by real-data training results.
- The extracted pose corpus exists only on one external USB drive (the raw
  archives were deleted after verification); there is no second copy.
- Per-modality validity statistics (§3) come from a 6,000-file sample, not
  the full corpus; the per-file `file_stats.csv` now covers every file and
  can replace them.
- The 500-frame training cutoff has not been tested against the 8.6 GB GPU,
  and length-bucketed batching is not built yet.
- Target-length statistics are for the GPT-2 tokenizer; the planned T5
  tokenizer will give different token counts.
- Marathi translation relies on a large (600M-param) fallback model since
  no dedicated Helsinki-NLP `en->mr` MarianMT model exists.
- Live webcam capture is not wired into the inference session in this
  phase (see §19).
- Sequence-length and target-token-length statistics in Stage 03 are
  computed from a random *sample* of the training split (documented as
  such in the stage's own output), not a full 127K-row scan, to keep
  dataset-validation fast.
