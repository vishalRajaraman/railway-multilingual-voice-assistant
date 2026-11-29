# Orchestrator Architecture

## 1. System Overview

The **Railway Voice Assistant** uses a three-tier architecture where the **Python Backend Orchestrator** (`orchestration/`) sits between the kiosk UI/Sarvam speech layer (`speech_to_text.py`, `speech/tts.py`, `static/`) and the stateless **Railway MCP Server** (`railway_mcp/`).

```mermaid
flowchart LR
    P["Passenger (Kiosk)"] -->|"Mic Audio"| UI["Frontend (static/)"]
    UI -->|"POST /api/transcribe"| STT["Sarvam STT (saaras:v4)"]
    STT -->|"transcript + language_code"| UI
    UI -->|"POST /api/chat"| ORCH["Python Orchestrator (orchestration/)"]
    ORCH <-->|"Streamable HTTP (/mcp) + Bearer"| MCP["Railway MCP Server (:8001)"]
    MCP <-->|"HTTPS + X-RailCore-Key"| RC["RailCore REST API"]
    ORCH <-->|"OpenAI-compatible /chat/completions"| NIM["NVIDIA Nemotron (NIM)"]
    ORCH -->|"Response text + language_code"| TTS["Sarvam TTS (bulbul:v2)"]
    TTS -->|"audio_base64 (WAV)"| UI
```

---

## 2. Component Responsibilities

### FastAPI Backend (`speech_to_text.py`)
- `GET /` — Serves [static/index.html](file:///c:/Users/Arjun%20R/OneDrive/Desktop/railway/static/index.html).
- `POST /api/transcribe` — Existing Sarvam AI `saaras:v4` STT endpoint.
- `POST /api/chat` — Receives `{ session_id, message, language_code, synthesize_speech }`, invokes `RailwayOrchestrator.handle_message()`, optionally calls `SarvamTTSClient.synthesize()`, and returns text, structured card data, and optional `audio_base64`.
- `POST /api/session/reset` — Resets an individual passenger's kiosk session.
- `GET /api/health` — Reports component readiness (`sarvam_stt_configured`, `sarvam_tts_configured`, `nvidia_nemotron_configured`, `mcp_server_available`).

### NVIDIA Nemotron Client (`orchestration/nemotron_client.py`)
- Calls `NVIDIA_BASE_URL/chat/completions` using `NVIDIA_API_KEY` and `NVIDIA_MODEL` (`nvidia/nemotron-3.5-lightning-30b-a3b`).
- Uses `max_tokens=1536` to accommodate reasoning models (`reasoning_content` is stripped and never exposed to passengers or TTS).
- Supports native OpenAI `tools` + `tool_calls` as well as a structured JSON fallback parser.
- Includes bounded retry on `429`/5xx/timeouts and scrubs secrets from all logs/errors.

### MCP Client (`orchestration/mcp_client.py`)
- Connects to `MCP_SERVER_URL` (`http://127.0.0.1:8001/mcp`) via `mcp.client.streamable_http.streamablehttp_client` with `Authorization: Bearer <MCP_AUTH_TOKEN>`.
- Discovers tools via `session.list_tools()` and converts their JSON schemas into OpenAI tool definitions.
- Executes `session.call_tool()` for `search_station`, `search_trains_between_stations`, `get_station_board`, and `get_train_live_status`.
- **Non-negotiable boundary:** Neither Nemotron nor the orchestrator ever calls RailCore directly.

### Session Management (`orchestration/session_store.py`)
- Maintains isolated `PassengerSession` objects keyed by `session_id` with configurable `SESSION_TTL_SECONDS` (default `1800`).
- Stores conversation messages, `language_code`, `origin_station` (`CBE`), `destination_station`, `candidate_trains`, `selected_train`, `pending_clarification`, and `last_tool_results`.
- Strictly isolated per passenger; never stored inside the MCP server.

### Validation & Guardrails (`orchestration/validation.py`)
- **Argument Validation:** Validates Nemotron tool arguments against Pydantic schemas before calling MCP.
- **Ask, Don't Auto-Pick:** When `search_trains_between_stations` returns multiple trains, stores `candidate_trains` in session, sets `requires_clarification=True`, and instructs Nemotron to ask the passenger to choose.
- **Contextual Selection:** Resolves follow-ups like `"The second one"` or `"22668"` directly from `session.candidate_trains` without repeating the train search.
- **30-Second Platform Freshness:** Validates `is_platform_fresh` (`source_age_seconds <= 30`), reconciles against `get_station_board` via `reconcile_board_and_status`, and triggers one fresh `max_age=0` retry if stale.

### Sarvam TTS (`speech/tts.py`)
- Async client for `https://api.sarvam.ai/text-to-speech` (`bulbul:v3`, speaker `priya`) preserving the passenger's `language_code` (normalizing short codes such as `ta` → `ta-IN`).
- Non-fatal fallback: if TTS fails, `/api/chat` still returns the text response with `tts_error` populated.
