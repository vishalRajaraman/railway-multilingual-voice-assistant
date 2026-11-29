"""End-to-end API & voice pipeline tests (Test 10 + FastAPI routes)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

import speech_to_text
from orchestration.engine import OrchestratorResponse
from speech.tts import TTSResult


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
