# Railway Multilingual Voice Assistant

A voice-first Indian Railway Station Assistant for railway station kiosks (initial station: **Coimbatore Junction / `CBE`**, timezone **`Asia/Kolkata`**).

This repository integrates:
1. **Frontend (`static/`)** — Microphone capture, transcript display, conversational assistant UI, and Sarvam TTS audio playback.
2. **Backend Orchestrator & Voice API (`speech_to_text.py`, `orchestration/`, `speech/`)** — Sarvam STT (`saaras:v4`), NVIDIA Nemotron reasoning + tool calling, isolated passenger sessions, 30s platform freshness validation, and Sarvam TTS (`bulbul:v3`).
3. **Railway MCP Server (`railway_mcp/`)** — Stateless Streamable HTTP MCP server exposing four atomic tools backed by **RailCore** (`https://ir.railcore.tech/v1`).

> **Disclaimer:** RailCore is an independent developer API and is **not affiliated with Indian Railways or IRCTC**.

---

## Architecture

```mermaid
flowchart LR
    P["Passenger (Kiosk)"] -->|Speech / Text| UI["Frontend (static/)"]
    UI -->|"/api/transcribe"| STT["Sarvam STT (saaras:v4)"]
    UI -->|"/api/chat"| ORCH["Python Orchestrator (orchestration/)"]
    ORCH <-->|"Reasoning & Tool Selection"| NIM["NVIDIA Nemotron (NIM)"]
    ORCH <-->|"Streamable HTTP (/mcp) + Bearer"| MCP["Railway MCP Server (:8001)"]
    MCP <-->|"HTTPS + X-RailCore-Key"| RC["RailCore API"]
    ORCH -->|"Final Text"| TTS["Sarvam TTS (bulbul:v3)"]
    TTS -->|WAV Audio| UI
```

Detailed documentation:
- [ORCHESTRATOR_IMPLEMENTATION_PLAN.md](ORCHESTRATOR_IMPLEMENTATION_PLAN.md)
- [ORCHESTRATOR_ARCHITECTURE.md](ORCHESTRATOR_ARCHITECTURE.md)
- [docs/INTEGRATION.md](docs/INTEGRATION.md)

---

## Prerequisites & Setup

1. Python 3.10+
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Copy [.env.example](.env.example) to `.env` and configure:
   - `SARVAM_API_KEY` (for STT and TTS)
   - `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL`
   - `RAILCORE_KEY`
   - `MCP_AUTH_TOKEN` (shared secret between orchestrator and MCP server)

---

## Running the Complete Application

Open **two terminals** in the project root:

**Terminal 1 — Start the Railway MCP Server (`port 8001`):**
```powershell
python -m railway_mcp.server
```

**Terminal 2 — Start the Kiosk Backend & Frontend (`port 8000`):**
```powershell
uvicorn speech_to_text:app --reload --port 8000
```

Then open **`http://127.0.0.1:8000`** in Chrome or Edge.
- Health check (Backend + MCP): `http://127.0.0.1:8000/api/health`
- Health check (MCP server): `http://127.0.0.1:8001/health`

---

## Running Tests

### Automated Unit & Integration Tests (38 mocked tests, no live API calls)
```powershell
pytest -v
```

### Optional Manual Live RailCore Check
```powershell
python tests/manual_live_check.py
```
