"""Sarvam AI Translate async client for native-script station names."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import httpx

from orchestration.config import OrchestratorSettings
from railway_mcp.errors import scrub_secrets
from speech.tts import normalize_tts_language

logger = logging.getLogger(__name__)

SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"


def prepare_station_name_for_translation(raw_name: str) -> str:
    """Normalize uppercase railway abbreviations into clean English for translation."""
    text = (raw_name or "").strip()
    if not text:
        return ""
    was_all_upper = text.isupper()
    text = re.sub(r"\bJN\.?", "Junction", text, flags=re.IGNORECASE)
    text = re.sub(r"\bCANTT?\.?", "Cantonment", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    if was_all_upper:
        # Preserve short uppercase acronyms like KSR, SMVT while title-casing city names
        words = [
            w if (len(w) <= 4 and w not in {"CITY", "EAST", "WEST", "ROAD", "TOWN"}) else w.title()
            for w in text.split()
        ]
        return " ".join(words)
    return text


class SarvamTranslateClient:
    """Async client for Sarvam AI Translate with in-memory station-name caching."""

    def __init__(
        self,
        settings: OrchestratorSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0),
            transport=transport,
        )
        self._cache: dict[tuple[str, str], str] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def translate_station_name(
        self,
        raw_name: str,
        *,
        target_language_code: str | None,
    ) -> str:
        """Translate/transliterate a station name into the target Indian language."""
        prepared = prepare_station_name_for_translation(raw_name)
        if not prepared:
            return raw_name

        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN" or not self._settings.sarvam_api_key:
            return prepared

        cache_key = (prepared.lower(), target_lang)
        if cache_key in self._cache:
            return self._cache[cache_key]

        payload: dict[str, Any] = {
            "input": prepared,
            "source_language_code": "en-IN",
            "target_language_code": target_lang,
            "model": "mayura:v1",
        }
        headers = {
            "api-subscription-key": self._settings.sarvam_api_key,
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(
                SARVAM_TRANSLATE_URL, json=payload, headers=headers
            )
            if response.is_success:
                data = response.json()
                translated = data.get("translated_text")
                if isinstance(translated, str) and translated.strip():
                    cleaned = translated.strip()
                    if target_lang == "ta-IN":
                        cleaned = cleaned.replace("வண்டி பாரத்", "வந்தே பாரத்")
                    self._cache[cache_key] = cleaned
                    return cleaned
        except (httpx.RequestError, ValueError) as exc:
            safe = scrub_secrets(str(exc), secrets=(self._settings.sarvam_api_key,))
            logger.warning("sarvam_translate_failed detail=%s", safe)

        return prepared

    async def localize_stations(
        self,
        stations: list[dict[str, Any]],
        *,
        target_language_code: str | None,
    ) -> list[dict[str, Any]]:
        """Return shallow copies of station dicts with ``localized_name`` populated."""
        if not stations:
            return stations

        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN":
            return stations

        async def _localize_one(st: dict[str, Any]) -> dict[str, Any]:
            base_name = str(
                st.get("display_name") or st.get("station_name") or st.get("station_code") or ""
            )
            localized = await self.translate_station_name(
                base_name, target_language_code=target_lang
            )
            copy = dict(st)
            copy["localized_name"] = localized
            return copy

        return list(await asyncio.gather(*(_localize_one(s) for s in stations[:5])))

    async def localize_trains(
        self,
        trains: list[dict[str, Any]],
        *,
        target_language_code: str | None,
    ) -> list[dict[str, Any]]:
        """Return shallow copies of train dicts with ``localized_train_name`` populated."""
        if not trains:
            return trains

        target_lang = normalize_tts_language(target_language_code)
        if target_lang == "en-IN":
            return trains

        async def _localize_one(tr: dict[str, Any]) -> dict[str, Any]:
            base_name = str(tr.get("train_name") or "").strip()
            copy = dict(tr)
            if base_name:
                copy["localized_train_name"] = await self.translate_station_name(
                    base_name, target_language_code=target_lang
                )
            return copy

        return list(await asyncio.gather(*(_localize_one(t) for t in trains[:6])))
