import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orchestration.config import OrchestratorSettings
from orchestration.engine import RailwayOrchestrator
from orchestration.mcp_client import RailwayMCPClient
from orchestration.nemotron_client import NemotronClient
from orchestration.session_store import SessionStore
from speech.translate import SarvamTranslateClient
from speech.tts import SarvamTTSClient, SarvamTTSError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text"

orchestrator_settings = OrchestratorSettings.from_env(load_dotenv_file=False)
session_store = SessionStore(
    ttl_seconds=orchestrator_settings.session_ttl_seconds,
    default_origin=orchestrator_settings.railway_origin_station,
    persist_path=".session_store.json",
)
nemotron_client = NemotronClient(orchestrator_settings)
mcp_client = RailwayMCPClient(orchestrator_settings)
tts_client = SarvamTTSClient(orchestrator_settings)
translate_client = SarvamTranslateClient(orchestrator_settings)
orchestrator = RailwayOrchestrator(
    orchestrator_settings,
    nemotron=nemotron_client,
    mcp_client=mcp_client,
    session_store=session_store,
    translate_client=translate_client,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        await nemotron_client.aclose()
        await tts_client.aclose()
        await translate_client.aclose()


app = FastAPI(title="Railway Station Passenger Support", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(orchestrator_settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(..., min_length=1, max_length=1000)
    language_code: str | None = Field(default=None, max_length=32)
    synthesize_speech: bool = True


class ResetSessionRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    mcp_ok = await mcp_client.check_health()
    return {
        "status": "ok",
        "origin_station": orchestrator_settings.railway_origin_station,
        "timezone": orchestrator_settings.railway_timezone,
        "components": {
            "sarvam_stt_configured": bool(SARVAM_API_KEY),
            "sarvam_tts_configured": bool(orchestrator_settings.sarvam_api_key),
            "nvidia_nemotron_configured": bool(orchestrator_settings.nvidia_api_key),
            "nvidia_model": orchestrator_settings.nvidia_model,
            "mcp_server_url": orchestrator_settings.mcp_server_url,
            "mcp_server_available": mcp_ok,
        },
    }


@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language_code: str | None = Form(default=None),
):
    if not SARVAM_API_KEY or not SARVAM_API_KEY.strip():
        raise HTTPException(
            status_code=503,
            detail={
                "code": "missing_api_key",
                "service": "Sarvam",
                "message": "Sarvam API key is not set.",
            },
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The recording is empty.")

    # Sarvam's synchronous speech-to-text endpoint accepts clips up to 30 seconds.
    files = {
        "file": (
            audio.filename or "recording.webm",
            audio_bytes,
            audio.content_type or "audio/webm",
        )
    }
    data = {"model": "saaras:v4", "mode": "transcribe"}
    if language_code and language_code.strip() and language_code.strip().lower() != "auto":
        data["language_code"] = language_code.strip()
    headers = {"api-subscription-key": SARVAM_API_KEY}

    try:
        response = requests.post(
            SARVAM_URL, headers=headers, files=files, data=data, timeout=90
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Sarvam: {exc}")

    if not response.ok:
        try:
            error_body = response.json()
        except ValueError:
            error_body = response.text
        if response.status_code in (401, 403):
            raise HTTPException(
                status_code=response.status_code,
                detail={
                    "code": "invalid_api_key",
                    "service": "Sarvam",
                    "message": "Sarvam API key is missing or invalid.",
                    "sarvam": error_body,
                },
            )
        raise HTTPException(
            status_code=response.status_code,
            detail={
                "code": "transcription_failed",
                "message": "Sarvam transcription request failed",
                "sarvam": error_body,
            },
        )

    result = response.json()
    return {
        "transcript": result.get("transcript", ""),
        "language_code": result.get("language_code"),
        "language_probability": result.get("language_probability"),
        "request_id": result.get("request_id"),
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    result = await orchestrator.handle_message(
        session_id=request.session_id,
        message=request.message,
        language_code=request.language_code,
    )
    logger.info(
        "chat_turn_complete session_id=%s tools_used=%s clarify=%s",
        result.session_id,
        result.tools_used,
        result.requires_clarification,
    )

    audio_base64: str | None = None
    audio_mime_type: str | None = None
    tts_error: str | None = None

    spoken_text = result.spoken_response or result.response
    display_text = result.display_response or result.response

    if request.synthesize_speech and spoken_text:
        try:
            tts = await tts_client.synthesize(
                text=spoken_text,
                language_code=result.language_code,
            )
            audio_base64 = tts.audio_base64
            audio_mime_type = tts.mime_type
        except SarvamTTSError as exc:
            tts_error = exc.message

    short_lang = (result.language_code or "en").split("-")[0].lower()
    return {
        "session_id": result.session_id,
        "response": display_text,
        "display_response": display_text,
        "spoken_response": spoken_text,
        "language": short_lang,
        "language_code": result.language_code,
        "requires_clarification": result.requires_clarification,
        "data": result.data,
        "tools_used": result.tools_used or [],
        "audio_base64": audio_base64,
        "audio_mime_type": audio_mime_type,
        "tts_error": tts_error,
    }


@app.post("/api/session/reset")
async def reset_session(request: ResetSessionRequest) -> dict[str, str]:
    session = session_store.reset(request.session_id)
    return {"status": "reset", "session_id": session.session_id}
