"""English -> target-language translation. English itself needs no translation model.

MarianMT (Helsinki-NLP/opus-mt-en-*) covers nl/hi/es/fr/de. Marathi has no
dedicated Helsinki-NLP en->mr model, so it falls back to a configured
multilingual model (NLLB-200). Models are lazy-loaded on first use and
cached in-process — never reloaded per call.
"""

from __future__ import annotations

from transformers import MarianMTModel, MarianTokenizer

from backend.core.logger import get_logger
from backend.phase3.constants import (
    MARATHI_FALLBACK_MODEL,
    MARATHI_FLORES_CODE,
    MARIAN_MODELS,
    SUPPORTED_LANGUAGES,
)

logger = get_logger(__name__)


class MultilingualTranslator:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._marian_cache: dict[str, tuple[MarianTokenizer, MarianMTModel]] = {}
        self._nllb_cache: tuple | None = None

    def _get_marian(self, lang: str):
        if lang not in self._marian_cache:
            model_name = MARIAN_MODELS[lang]
            logger.info(f"Lazy-loading MarianMT model for '{lang}': {model_name}")
            tok = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name).to(self.device).eval()
            self._marian_cache[lang] = (tok, model)
        return self._marian_cache[lang]

    def _get_nllb(self):
        if self._nllb_cache is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            logger.info(
                f"Lazy-loading Marathi fallback model: {MARATHI_FALLBACK_MODEL}"
            )
            tok = AutoTokenizer.from_pretrained(MARATHI_FALLBACK_MODEL)
            model = (
                AutoModelForSeq2SeqLM.from_pretrained(MARATHI_FALLBACK_MODEL)
                .to(self.device)
                .eval()
            )
            self._nllb_cache = (tok, model)
        return self._nllb_cache

    def translate(self, english_text: str, target_lang: str) -> str:
        if target_lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language '{target_lang}'. Supported: {SUPPORTED_LANGUAGES}"
            )
        if target_lang == "en":
            return english_text

        try:
            if target_lang == "mr":
                tok, model = self._get_nllb()
                tok.src_lang = "eng_Latn"
                inputs = tok(english_text, return_tensors="pt").to(self.device)
                forced_bos = tok.convert_tokens_to_ids(MARATHI_FLORES_CODE)
                out = model.generate(
                    **inputs, forced_bos_token_id=forced_bos, max_new_tokens=128
                )
                return tok.decode(out[0], skip_special_tokens=True)

            tok, model = self._get_marian(target_lang)
            inputs = tok(english_text, return_tensors="pt", truncation=True).to(
                self.device
            )
            out = model.generate(**inputs, max_new_tokens=128)
            return tok.decode(out[0], skip_special_tokens=True)
        except Exception as e:
            logger.error(
                f"Translation failed (lang={target_lang}, text={english_text!r}): {e}"
            )
            raise
