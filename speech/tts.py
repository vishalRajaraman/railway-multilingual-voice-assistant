"""Sarvam AI Text-to-Speech (TTS) async client."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from orchestration.config import OrchestratorSettings
from railway_mcp.errors import scrub_secrets

logger = logging.getLogger(__name__)

# Sarvam TTS supports BCP-47 Indian language codes
SUPPORTED_TTS_LANGUAGES: frozenset[str] = frozenset(
    {
        "en-IN",
        "hi-IN",
        "ta-IN",
        "te-IN",
        "kn-IN",
        "ml-IN",
        "bn-IN",
        "mr-IN",
        "gu-IN",
        "pa-IN",
        "od-IN",
    }
)


class SarvamTTSError(Exception):
    """Safe error raised when Sarvam TTS fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TTSResult:
    """Synthesized speech audio payload."""

    audio_base64: str
    mime_type: str = "audio/wav"
    language_code: str = "en-IN"


def clean_text_for_speech(text: str, *, max_chars: int = 500) -> str:
    """Strip markdown, station-code brackets, list numbers, and add natural TTS pauses."""
    cleaned = (text or "").replace("→", " to ").replace("≈", "about ").replace("\u25cc", "")
    cleaned = cleaned.replace("வண்டி பாரத்", "வந்தே பாரத்")
    cleaned = re.sub(r"\s*\([A-Z0-9]{2,6}\)", "", cleaned)
    cleaned = re.sub(r"(?:^|\n)\s*\d+[.)]\s+", ". ", cleaned)
    cleaned = re.sub(r"\bJn\.?", "Junction", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bEXP\b", "Express", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bSF\b", "Superfast", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bSPL\b", "Special", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[*_`#>]+", "", cleaned)
    # Prevent Sarvam Tamil TTS from reading "6:00 மணிக்கு" as "aaru maniku maniku"
    cleaned = re.sub(r"\b(\d{1,2}):00\s+(மணிக்கு|மணி)\b", r"\1 \2", cleaned)
    # Collapse duplicate punctuation like ":." or ".."
    cleaned = re.sub(r":+\s*[.,]+", ". ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    # Add natural speech pauses at line breaks, colons (not times like 11:50), semicolons, and dashes
    cleaned = re.sub(r"(?<![.!?।,])\s*\n+\s*", ". ", cleaned)
    cleaned = re.sub(r"\b(AM|PM)\s+(?=[^\d.,!?।])", r"\1, ", cleaned)
    cleaned = re.sub(r":\s+", ", ", cleaned)
    cleaned = re.sub(r";\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+[–—]\s+", ", ", cleaned)
    cleaned = re.sub(r"^\.\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if len(cleaned) <= max_chars:
        return cleaned

    # Trim at the last complete sentence boundary within max_chars (supports '.' and Indic danda '।')
    window = cleaned[:max_chars]
    for sep in (". ", "। ", "? ", "! "):
        idx = window.rfind(sep)
        if idx >= max_chars // 2:
            return window[: idx + 1].strip()
    last_space = window.rfind(" ")
    return (window[:last_space] if last_space > 0 else window).strip()


def normalize_tts_language(language_code: str | None) -> str:
    if not language_code:
        return "en-IN"
    cleaned = language_code.strip()
    if cleaned in SUPPORTED_TTS_LANGUAGES:
        return cleaned
    short = cleaned.split("-")[0].lower()
    mapping = {
        "en": "en-IN",
        "hi": "hi-IN",
        "ta": "ta-IN",
        "te": "te-IN",
        "kn": "kn-IN",
        "ml": "ml-IN",
        "bn": "bn-IN",
        "mr": "mr-IN",
        "gu": "gu-IN",
        "pa": "pa-IN",
        "or": "od-IN",
        "od": "od-IN",
    }
    return mapping.get(short, "en-IN")


class SarvamTTSClient:
    """Async client for Sarvam AI Text-to-Speech."""

    def __init__(
        self,
        settings: OrchestratorSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def synthesize(
        self,
        *,
        text: str,
        language_code: str | None = None,
    ) -> TTSResult:
        if not self._settings.sarvam_api_key:
            raise SarvamTTSError("MISSING_SARVAM_KEY", "Sarvam API key is not configured.")

        chunk = clean_text_for_speech(text, max_chars=500)
        if not chunk:
            raise SarvamTTSError("EMPTY_TEXT", "Cannot synthesize empty text.")

        target_lang = normalize_tts_language(language_code)

        payload: dict[str, Any] = {
            "inputs": [chunk],
            "target_language_code": target_lang,
            "speaker": self._settings.sarvam_tts_speaker,
            "model": self._settings.sarvam_tts_model,
            "pace": self._settings.sarvam_tts_pace,
        }
        headers = {
            "api-subscription-key": self._settings.sarvam_api_key,
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(
                self._settings.sarvam_tts_url, json=payload, headers=headers
            )
        except httpx.TimeoutException as exc:
            raise SarvamTTSError("TTS_TIMEOUT", "Speech synthesis timed out.") from exc
        except httpx.RequestError as exc:
            safe = scrub_secrets(str(exc), secrets=(self._settings.sarvam_api_key,))
            logger.warning("sarvam_tts_request_error", extra={"detail": safe})
            raise SarvamTTSError("TTS_UNAVAILABLE", "Could not reach Sarvam TTS.") from exc

        if not response.is_success:
            logger.warning(
                "sarvam_tts_failed status=%s body=%s",
                response.status_code,
                response.text[:300],
            )
            raise SarvamTTSError(
                "TTS_FAILED",
                f"Sarvam TTS returned status {response.status_code}.",
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise SarvamTTSError("TTS_INVALID_RESPONSE", "Malformed Sarvam TTS response.") from exc

        audios = data.get("audios")
        if not isinstance(audios, list) or not audios or not isinstance(audios[0], str):
            raise SarvamTTSError("TTS_EMPTY_AUDIO", "Sarvam TTS returned no audio.")

        return TTSResult(
            audio_base64=audios[0],
            mime_type="audio/wav",
            language_code=target_lang,
        )
