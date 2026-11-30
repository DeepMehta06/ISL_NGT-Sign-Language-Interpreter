"""End-to-end inference: pose -> preprocessing -> English -> MarianMT -> TTS.

Measures and reports per-stage latency (pose preprocessing, encoder,
decoder/beam-search, translation, TTS, total). "Real-time" is never claimed
without measurement (see docs/phases/PHASE_3.md, Inference).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from pose_format import Pose

from backend.core.logger import get_logger
from backend.phase3.constants import MAX_GENERATION_LENGTH
from backend.phase3.data.preprocessor import PosePreprocessor
from backend.phase3.data.tokenizer import Phase3Tokenizer
from backend.phase3.evaluation.beam_search import beam_search_generate
from backend.phase3.models.translator import Phase3Translator
from backend.phase3.multilingual.translator import MultilingualTranslator
from backend.phase3.multilingual.tts import synthesize

logger = get_logger(__name__)


@dataclass
class InferenceResult:
    english_text: str
    translated_text: str
    target_lang: str
    audio_mp3: bytes
    latency_ms: dict[str, float]


class InferencePipeline:
    def __init__(
        self,
        model: Phase3Translator,
        tokenizer: Phase3Tokenizer,
        device: str,
        translator: MultilingualTranslator | None = None,
    ):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.preprocessor = PosePreprocessor()
        self.translator = translator or MultilingualTranslator(device="cpu")

    def run(self, pose: Pose, target_lang: str = "en") -> InferenceResult:
        latency: dict[str, float] = {}

        t0 = time.perf_counter()
        processed = self.preprocessor.process(pose)
        latency["preprocessing_ms"] = (time.perf_counter() - t0) * 1000

        def to_batch(x):
            return torch.from_numpy(x).unsqueeze(0).to(self.device)

        body, body_valid = to_batch(processed.body), to_batch(processed.body_valid)
        hands, hands_valid = to_batch(processed.hands), to_batch(processed.hands_valid)
        face, face_valid = to_batch(processed.face), to_batch(processed.face_valid)
        src_pad = torch.zeros(1, processed.length, dtype=torch.bool, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            memory = self.model.encode(
                body, body_valid, hands, hands_valid, face, face_valid, src_pad
            )
        latency["encoder_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        sequences = beam_search_generate(
            self.model,
            body,
            body_valid,
            hands,
            hands_valid,
            face,
            face_valid,
            src_pad,
            max_length=MAX_GENERATION_LENGTH,
        )
        latency["decoder_ms"] = (time.perf_counter() - t0) * 1000
        english_text = self.tokenizer.decode(sequences[0])

        t0 = time.perf_counter()
        translated_text = self.translator.translate(english_text, target_lang)
        latency["translation_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        audio = synthesize(translated_text, target_lang)
        latency["tts_ms"] = (time.perf_counter() - t0) * 1000

        latency["total_ms"] = sum(latency.values())
        logger.info(f"Inference latency breakdown: {latency}")

        return InferenceResult(
            english_text=english_text,
            translated_text=translated_text,
            target_lang=target_lang,
            audio_mp3=audio,
            latency_ms=latency,
        )
