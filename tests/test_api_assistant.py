"""End-to-end API & voice pipeline tests (Test 10 + FastAPI routes)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

import speech_to_text
from orchestration.config import OrchestratorSettings
from orchestration.engine import OrchestratorResponse
from speech.translate import SarvamTranslateClient, prepare_station_name_for_translation
from speech.tts import TTSResult, clean_text_for_speech


@pytest.mark.asyncio
async def test_api_health_and_session_reset():
    transport = httpx.ASGITransport(app=speech_to_text.app)
    with patch.object(speech_to_text.mcp_client, "check_health", new=AsyncMock(return_value=True)):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/api/health")
            assert health.status_code == 200
            body = health.json()
            assert body["status"] == "ok"
            assert body["origin_station"] == "CBE"
            assert body["components"]["mcp_server_available"] is True

            reset = await client.post("/api/session/reset", json={"session_id": "kiosk-1"})
            assert reset.status_code == 200
            assert reset.json() == {"status": "reset", "session_id": "kiosk-1"}


@pytest.mark.asyncio
async def test_10_end_to_end_voice_pipeline_chat_and_sarvam_tts():
    mocked_orch_res = OrchestratorResponse(
        session_id="kiosk-voice-1",
        response="Train 22668 departs Coimbatore Junction at 19:30.",
        language_code="ta-IN",
        requires_clarification=False,
        data={"type": "train_options", "trains": [{"train_number": "22668"}]},
        tools_used=["search_trains_between_stations"],
    )
    mocked_tts_res = TTSResult(
        audio_base64="UklGRg==",
        mime_type="audio/wav",
        language_code="ta-IN",
    )

    transport = httpx.ASGITransport(app=speech_to_text.app)
    with (
        patch.object(
            speech_to_text.orchestrator,
            "handle_message",
            new=AsyncMock(return_value=mocked_orch_res),
        ),
        patch.object(
            speech_to_text.tts_client,
            "synthesize",
            new=AsyncMock(return_value=mocked_tts_res),
        ),
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/chat",
                json={
                    "session_id": "kiosk-voice-1",
                    "message": "Coimbatore to Madurai trains",
                    "language_code": "ta-IN",
                    "synthesize_speech": True,
                },
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "kiosk-voice-1"
    assert data["language_code"] == "ta-IN"
    assert data["audio_base64"] == "UklGRg=="
    assert data["audio_mime_type"] == "audio/wav"
    assert data["tts_error"] is None
    assert "22668" in data["response"]


def test_clean_text_for_speech_multilingual_and_sentence_trim():
    raw = "**KSR Bengaluru (SBC)** → கோயம்புத்தூர் Jn. (CBE) ◌।"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "(SBC)" not in cleaned
    assert "(CBE)" not in cleaned
    assert "\u25cc" not in cleaned
    assert "Junction" in cleaned
    assert " to " in cleaned

    long_text = ("Train 22668 departs at 7:30 PM. " * 25).strip()
    trimmed = clean_text_for_speech(long_text, max_chars=500)
    assert len(trimmed) <= 500
    assert trimmed.endswith(".")


@pytest.mark.asyncio
async def test_sarvam_translate_client_caches_and_localizes_stations():
    assert prepare_station_name_for_translation("YESVANTPUR JN.") == "Yesvantpur Junction"
    assert prepare_station_name_for_translation("BENGALURU CANT.") == "Bengaluru Cantonment"

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"translated_text": "யேசுந்தன்புர் சந்திப்பு"})

    client = SarvamTranslateClient(
        OrchestratorSettings(sarvam_api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )
    try:
        first = await client.localize_stations(
            [{"station_code": "YPR", "station_name": "YESVANTPUR JN."}],
            target_language_code="ta-IN",
        )
        second = await client.localize_stations(
            [{"station_code": "YPR", "station_name": "YESVANTPUR JN."}],
            target_language_code="ta-IN",
        )
    finally:
        await client.aclose()

    assert calls == 1  # Second call served from cache
    assert first[0]["localized_name"] == "யேசுந்தன்புர் சந்திப்பு"
    assert second[0]["localized_name"] == "யேசுந்தன்புர் சந்திப்பு"
