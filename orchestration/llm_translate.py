"""LLM-powered batch transliteration for station and train names with in-memory caching."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from orchestration.nemotron_client import NemotronClient, NemotronClientError
from speech.translate import prepare_station_name_for_translation
from speech.tts import normalize_tts_language

logger = logging.getLogger(__name__)

_LANG_DISPLAY = {
    "ta-IN": "Tamil",
    "hi-IN": "Hindi",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "bn-IN": "Bengali",
    "mr-IN": "Marathi",
    "gu-IN": "Gujarati",
    "pa-IN": "Punjabi",
    "od-IN": "Odia",
}


_SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "ta-IN": (0x0B80, 0x0BFF),
    "hi-IN": (0x0900, 0x097F),
    "mr-IN": (0x0900, 0x097F),
    "te-IN": (0x0C00, 0x0C7F),
    "kn-IN": (0x0C80, 0x0CFF),
    "ml-IN": (0x0D00, 0x0D7F),
    "bn-IN": (0x0980, 0x09FF),
    "gu-IN": (0x0A80, 0x0AFF),
    "pa-IN": (0x0A00, 0x0A7F),
    "od-IN": (0x0B00, 0x0B7F),
}

_FOREIGN_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\u0400-\u04FF\u4E00-\u9FFF]")


def _is_clean_target_script(text: str, target_lang: str) -> bool:
    """Reject outputs containing Arabic/Urdu, Cyrillic, CJK, or wrong Indic scripts."""
    if _FOREIGN_SCRIPT_RE.search(text):
        return False
    expected = _SCRIPT_RANGES.get(target_lang)
    if not expected:
        return True
    lo, hi = expected
    for ch in text:
        code = ord(ch)
        # Allow ASCII/Latin-extended, General Punctuation (ZWNJ/ZWJ/dashes/quotes), and target script
        if code > 0x024F and not (0x2000 <= code <= 0x206F) and not (lo <= code <= hi):
            return False
    return True


class LLMTranslateClient:
    """Batch-transliterate railway station and train names using the configured LLM."""

    def __init__(self, llm: NemotronClient) -> None:
        self._llm = llm
        self._cache: dict[tuple[str, str], str] = {}

    async def aclose(self) -> None:
        pass

    async def _batch_transliterate(
        self,
        names: list[str],
        *,
        target_language_code: str | None,
    ) -> dict[str, str]:
        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN" or not names:
            return {}

        prepared_map: dict[str, str] = {}
        missing: list[str] = []
        results: dict[str, str] = {}

        for raw in names:
            prep = prepare_station_name_for_translation(raw)
            if not prep:
                continue
            prepared_map[raw] = prep
            cache_key = (prep.lower(), target_lang)
            if cache_key in self._cache:
                results[raw] = self._cache[cache_key]
            elif prep not in missing:
                missing.append(prep)

        if missing:
            lang_name = _LANG_DISPLAY.get(target_lang, target_lang)
            prompt = (
                f"Transliterate these Indian Railway station/train names into PURE {lang_name} script ONLY. "
                f"Every non-digit character MUST be in the {lang_name} script — NEVER output Arabic, Urdu, "
                "Persian, Hindi/Devanagari (unless target is Hindi/Marathi), or any other foreign script characters. "
                "Keep proper nouns phonetic (e.g. in Tamil: 'Vande Bharat' -> 'வந்தே பாரத்', "
                "'Garib Rath' -> 'கரீப் ரத்', 'Express' -> 'எக்ஸ்பிரஸ்', 'Junction' -> 'சந்திப்பு', 'SF' -> 'எஸ்எஃப்'). "
                "Return ONLY a JSON object mapping each input string exactly to its transliterated string."
            )
            try:
                turn = await self._llm.chat_completion(
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(missing, ensure_ascii=False)},
                    ],
                    tools=None,
                    temperature=0.0,
                    max_tokens=1536,
                )
                text = (turn.content or "").strip()
                match = re.search(r"\{.*\}", text, re.DOTALL)
                if match:
                    text = match.group(0)
                parsed = json.loads(text) if text else None
                if isinstance(parsed, dict):
                    for prep in missing:
                        val = parsed.get(prep)
                        if isinstance(val, str) and val.strip():
                            cleaned = val.strip()
                            if target_lang == "ta-IN":
                                cleaned = cleaned.replace("வண்டி பாரத்", "வந்தே பாரத்")
                            if _is_clean_target_script(cleaned, target_lang):
                                self._cache[(prep.lower(), target_lang)] = cleaned
                            else:
                                logger.warning("llm_transliterate_foreign_script_rejected raw=%r out=%r", prep, cleaned)
            except (NemotronClientError, ValueError, TypeError) as exc:
                logger.warning("llm_transliterate_failed detail=%s", exc)

        for raw, prep in prepared_map.items():
            if raw not in results:
                results[raw] = self._cache.get((prep.lower(), target_lang), prep)
        return results

    async def translate_station_name(
        self,
        raw_name: str,
        *,
        target_language_code: str | None,
    ) -> str:
        mapped = await self._batch_transliterate(
            [raw_name], target_language_code=target_language_code
        )
        return mapped.get(raw_name, prepare_station_name_for_translation(raw_name) or raw_name)

    async def localize_stations(
        self,
        stations: list[dict[str, Any]],
        *,
        target_language_code: str | None,
    ) -> list[dict[str, Any]]:
        if not stations:
            return stations
        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN":
            return stations

        subset = stations[:5]
        raw_names = [
            str(st.get("display_name") or st.get("station_name") or st.get("station_code") or "")
            for st in subset
        ]
        mapped = await self._batch_transliterate(raw_names, target_language_code=target_lang)
        localized: list[dict[str, Any]] = []
        for st, raw in zip(subset, raw_names):
            copy = dict(st)
            copy["localized_name"] = mapped.get(raw, raw)
            localized.append(copy)
        return localized

    async def localize_trains(
        self,
        trains: list[dict[str, Any]],
        *,
        target_language_code: str | None,
    ) -> list[dict[str, Any]]:
        if not trains:
            return trains
        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN":
            return trains

        subset = trains[:6]
        raw_names = [str(tr.get("train_name") or "").strip() for tr in subset]
        mapped = await self._batch_transliterate(
            [n for n in raw_names if n], target_language_code=target_lang
        )
        localized: list[dict[str, Any]] = []
        for tr, raw in zip(subset, raw_names):
            copy = dict(tr)
            if raw:
                copy["localized_train_name"] = mapped.get(raw, raw)
            localized.append(copy)
        return localized
