"""gTTS wrapper: text (in any supported language) -> MP3 bytes."""

from __future__ import annotations

import io

from gtts import gTTS

from backend.core.logger import get_logger

logger = get_logger(__name__)

# gTTS language codes differ slightly from our internal codes (both nl/hi/es/fr/de/en match; mr matches too).
_GTTS_LANG_MAP = {
    "en": "en",
    "nl": "nl",
    "hi": "hi",
    "mr": "mr",
    "es": "es",
    "fr": "fr",
    "de": "de",
}


def synthesize(text: str, lang: str) -> bytes:
    """Returns MP3 bytes for `text` spoken in `lang`. Raises on failure (never silently skipped)."""
    gtts_lang = _GTTS_LANG_MAP.get(lang)
    if gtts_lang is None:
        raise ValueError(f"No gTTS mapping for language '{lang}'")
    try:
        tts = gTTS(text=text, lang=gtts_lang)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception as e:
        logger.error(f"TTS synthesis failed (lang={lang}, text={text!r}): {e}")
        raise
