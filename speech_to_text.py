import os

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text"

app = FastAPI(title="Railway Station Passenger Support")

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    if not SARVAM_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Sarvam API key is missing. Add SARVAM_API_KEY to your .env file.",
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
    headers = {"api-subscription-key": SARVAM_API_KEY}

    try:
        response = requests.post(
            SARVAM_URL, headers=headers, files=files, data=data, timeout=90
        )
        print("SARVAM STATUS:", response.status_code)
        print("SARVAM RESPONSE:", response.text)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Sarvam: {exc}")

    if not response.ok:
        try:
            error_body = response.json()
        except ValueError:
            error_body = response.text
        raise HTTPException(
            status_code=response.status_code,
            detail={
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
