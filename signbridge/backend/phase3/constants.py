"""Phase 3 architecture constants — locked values, see docs/phases/PHASE_3.md.

Every numeric hyperparameter used anywhere in ``backend/phase3`` must be
imported from this module. Nothing here is arbitrary: values match the
finalized Phase 3 architecture spec exactly.
"""

# ── Raw pose-format component point counts (verified against actual .pose
#    files during Stage 01/02 inspection — see docs/phases/PHASE_3.md §Dataset) ─
POSE_LANDMARKS_POINTS = 33
FACE_LANDMARKS_POINTS_FULL = 468
LEFT_HAND_LANDMARKS_POINTS = 21
RIGHT_HAND_LANDMARKS_POINTS = 21
POSE_WORLD_LANDMARKS_POINTS = 33
TOTAL_RAW_POINTS = (
    POSE_LANDMARKS_POINTS
    + FACE_LANDMARKS_POINTS_FULL
    + LEFT_HAND_LANDMARKS_POINTS
    + RIGHT_HAND_LANDMARKS_POINTS
    + POSE_WORLD_LANDMARKS_POINTS
)  # 576, matches raw (T, 576, 3) / (T, 576) confidence

# ── Exact 68-point face subset (indices inside the 468-point FACE_LANDMARKS
#    component). Order is fixed: eyes -> eyebrows -> nose -> lips -> jaw. ──────
FACE_LANDMARK_INDICES: dict[str, list[int]] = {
    "eyes": [
        33,
        7,
        163,
        144,
        145,
        153,
        154,
        155,
        263,
        249,
        390,
        373,
        374,
        380,
        381,
        382,
    ],
    "eyebrows": [
        46,
        53,
        52,
        65,
        55,
        276,
        283,
        282,
        295,
        285,
    ],
    "nose": [
        168,
        6,
        197,
        195,
        5,
        4,
        1,
        19,
        2,
        98,
    ],
    "lips": [
        61,
        40,
        37,
        0,
        267,
        270,
        291,
        375,
        321,
        405,
        314,
        17,
        84,
        181,
        91,
        146,
        78,
        81,
        13,
        312,
    ],
    "jaw": [
        10,
        152,
        251,
        21,
        454,
        234,
        323,
        93,
        361,
        132,
        378,
        149,
    ],
}
FACE_INDICES_FLAT: list[int] = (
    FACE_LANDMARK_INDICES["eyes"]
    + FACE_LANDMARK_INDICES["eyebrows"]
    + FACE_LANDMARK_INDICES["nose"]
    + FACE_LANDMARK_INDICES["lips"]
    + FACE_LANDMARK_INDICES["jaw"]
)
assert (
    len(FACE_INDICES_FLAT) == 68
), f"expected 68 face indices, got {len(FACE_INDICES_FLAT)}"
assert len(set(FACE_INDICES_FLAT)) == 68, "face indices must be unique"
assert all(
    0 <= i <= 467 for i in FACE_INDICES_FLAT
), "face indices must be within [0, 467]"
assert not (
    set(FACE_INDICES_FLAT) & set(range(468, 478))
), "iris landmarks 468-477 must not be used"

FACE_LANDMARKS_POINTS = 68  # selected subset, not the full 468

# ── Body/hands/face flattened coordinate-channel input dims (points * 3) ─────
# Body = POSE_LANDMARKS (image-space, 33) + POSE_WORLD_LANDMARKS (world-space, 33)
BODY_POINTS = POSE_LANDMARKS_POINTS + POSE_WORLD_LANDMARKS_POINTS  # 66
BODY_INPUT_DIM = BODY_POINTS * 3  # 198
HANDS_POINTS = LEFT_HAND_LANDMARKS_POINTS + RIGHT_HAND_LANDMARKS_POINTS  # 42
HANDS_INPUT_DIM = HANDS_POINTS * 3  # 126
FACE_INPUT_DIM = FACE_LANDMARKS_POINTS * 3  # 204
assert BODY_INPUT_DIM == 198
assert HANDS_INPUT_DIM == 126
assert FACE_INPUT_DIM == 204

# ── Modality encoders ──────────────────────────────────────────────────────
MODALITY_EMBED_DIM = 128
FUSION_DIM = MODALITY_EMBED_DIM * 3  # 384

# ── Pretrained translator (T5) ──────────────────────────────────────────────
T5_MODEL_NAME = "google-t5/t5-small"
T5_HIDDEN_DIM = 512  # t5-small d_model; t5-base is 768
DROPOUT = 0.1

# ── Temporal / preprocessing ────────────────────────────────────────────────
TARGET_FPS = 25
TEMPORAL_DOWNSAMPLE_FACTOR = 2
CONFIDENCE_THRESHOLD = 0.5
MIN_SCALE = 1e-6
IMAGE_SHOULDER_LANDMARK_LEFT = 11  # LEFT_SHOULDER index within POSE_LANDMARKS (33)
IMAGE_SHOULDER_LANDMARK_RIGHT = 12  # RIGHT_SHOULDER index within POSE_LANDMARKS (33)

# ── Data cleaning ───────────────────────────────────────────────────────────
BAD_RECORDING_MIN_VALID_FRAC = 0.5
TRAIN_MAX_SRC_LENGTH = 500
LENGTH_CUTOFF_CANDIDATES = (300, 400, 500, 600, 800)

# ── Modality dropout (training only) ────────────────────────────────────────
MODALITY_DROPOUT_P = 0.1
MODALITY_NAMES = ("body", "hands", "face")

# ── Tokenizer / generation ──────────────────────────────────────────────────
MAX_TARGET_TOKENS = 64
BEAM_SIZE = 4
LENGTH_PENALTY = 1.0
MAX_GENERATION_LENGTH = 64

# ── Training ─────────────────────────────────────────────────────────────────
ADAM_BETAS = (0.9, 0.98)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.01
POSE_PEAK_LR = 1e-3  # pose encoders + adapter: trained from scratch
T5_PEAK_LR = 1e-4  # pretrained T5: nudged gently so its language skill survives
WARMUP_STEPS = 2000
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
EFFECTIVE_BATCH_SIZE = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS  # 32
GRADIENT_CLIP_NORM = 1.0
LABEL_SMOOTHING = 0.1
EARLY_STOPPING_PATIENCE = 10
MAX_EPOCHS = 50

# ── Smoke test ───────────────────────────────────────────────────────────────
SMOKE_TEST_NUM_SAMPLES = 5000
SMOKE_TEST_EPOCHS = 5

# ── Multilingual ─────────────────────────────────────────────────────────────
MARIAN_MODELS: dict[str, str] = {
    "nl": "Helsinki-NLP/opus-mt-en-nl",
    "hi": "Helsinki-NLP/opus-mt-en-hi",
    "es": "Helsinki-NLP/opus-mt-en-es",
    "fr": "Helsinki-NLP/opus-mt-en-fr",
    "de": "Helsinki-NLP/opus-mt-en-de",
}
# Marathi has no dedicated Helsinki-NLP opus-mt en->mr model; fall back to a
# multilingual model that covers Marathi (configurable, see multilingual/translator.py).
MARATHI_FALLBACK_MODEL = "facebook/nllb-200-distilled-600M"
MARATHI_FLORES_CODE = "mar_Deva"
SUPPORTED_LANGUAGES = ("en", "nl", "hi", "mr", "es", "fr", "de")
