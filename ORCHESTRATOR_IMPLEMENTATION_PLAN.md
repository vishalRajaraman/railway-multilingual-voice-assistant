# Orchestrator Implementation Plan

## 1. Existing Architecture & Reconnaissance

### Working Components
1. **Frontend (`static/index.html`, `static/app.js`, `static/styles.css`)**
   - Plain HTML/CSS/JS served by FastAPI (`speech_to_text.py`).
   - Captures microphone audio via `MediaRecorder` (`audio/webm;codecs=opus` / `audio/webm` / `audio/mp4`, up to 20 seconds) and `POST`s `FormData` to `/api/transcribe`.
   - Displays transcript, detected `language_code`, and `language_probability`.
2. **Sarvam Speech-to-Text (`speech_to_text.py`)**
   - FastAPI app (`app = FastAPI(title="Railway Station Passenger Support")`) exposing `GET /` and `POST /api/transcribe`.
   - Calls `https://api.sarvam.ai/speech-to-text` (`model=saaras:v4`, `mode=transcribe`) using `SARVAM_API_KEY`.
   - **Sarvam TTS**: Not yet implemented in the repository.
3. **Railway MCP Server (`railway_mcp/`)**
   - Started via `python -m railway_mcp.server` on `0.0.0.0:8001` (`MCP_HOST`, `MCP_PORT`).
   - Transport: **Streamable HTTP** (`stateless_http=True`, `json_response=True`) at `/mcp`, plus `GET /health`.
   - Protected by `MCP_AUTH_TOKEN` (`Authorization: Bearer <token>`).
   - Exposes four atomic tools backed by RailCore (`https://ir.railcore.tech/v1`):
     - `search_station(query: str, limit: int = 5)`
     - `search_trains_between_stations(to_station: str, journey_date: str, from_station: str | None = None, quota: str = "GN", match: str = "city")`
     - `get_station_board(station_code: str | None = None, window_hours: int = 4)`
     - `get_train_live_status(train_number: str, journey_date: str | None = None, max_age: int = 0)`
   - All tools return the normalized `MCPToolResult` envelope (`tool`, `status`, `data`, `metadata`, `error`).
4. **NVIDIA Nemotron (`.env`)**
   - Configured with `NVIDIA_API_KEY`, `NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1`, `NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b`.
   - Live probe confirmed `POST /v1/chat/completions` returns `200 OK` and that `nemotron-3.5-lightning-30b-a3b` is a reasoning model (`reasoning_content` + OpenAI-compatible `tools` / `tool_calls`).

### Identified Integration Points
- `speech_to_text.py` is the existing FastAPI entry point serving `static/` and `/api/transcribe`. Extending it with `/api/chat`, `/api/health`, `/api/tts`, and `/api/session/reset` keeps the existing server port (`8000`) and avoids duplicating FastAPI apps.
- `orchestration/` will connect to `railway_mcp` exclusively over `mcp.client.streamable_http.streamablehttp_client` + `ClientSession` (never bypassing MCP to call RailCore).
- `speech/tts.py` will add Sarvam TTS (`https://api.sarvam.ai/text-to-speech`) using the existing `SARVAM_API_KEY`.

---

## 2. Proposed Orchestrator Architecture

```text
static/ (UI + Mic + Audio Player)
   │
   ├── POST /api/transcribe ──► Sarvam STT (saaras:v4)
   │
   ├── POST /api/chat ────────► orchestrator/ (Engine + SessionStore)
   │                               ├── NVIDIA Nemotron (NIM /chat/completions)
   │                               ├── MCP Client (Streamable HTTP -> :8001/mcp)
   │                               ├── Platform Freshness & Reconciliation (30s)
   │                               └── Sarvam TTS (speech/tts.py) -> audio_base64
   │
   └── GET /api/health ───────► Component health (STT, NIM, MCP, TTS)
```

### Modules to Create
- `orchestration/__init__.py`
- `orchestration/config.py` — Loads `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL`, `MCP_SERVER_URL`, `MCP_AUTH_TOKEN`, `SARVAM_API_KEY`, `RAILWAY_ORIGIN_STATION`, `RAILWAY_TIMEZONE`, `PLATFORM_FRESHNESS_SECONDS`, `SESSION_TTL_SECONDS`.
- `orchestration/session_store.py` — Isolated per-`session_id` store with TTL expiration, conversation history, `language_code`, `candidate_trains`, `selected_train`, `pending_clarification`, and `last_tool_results`.
- `orchestration/mcp_client.py` — Async MCP client connecting via `streamablehttp_client`, discovering tool schemas (`list_tools`), and invoking `call_tool`.
- `orchestration/nemotron_client.py` — Async `httpx` client for NVIDIA NIM `/chat/completions` with generous `max_tokens` (for reasoning models), native `tools` support + structured fallback, bounded retries, and secret scrubbing.
- `orchestration/validation.py` — Enforces:
  - Ask-don't-auto-pick when multiple trains match.
  - Ordinal / contextual train selection ("the second one", "22668", etc.) from session `candidate_trains`.
  - 30-second platform freshness validation & board/status conflict reconciliation (auto-retrying once with `max_age=0` if stale, then warning if still stale).
- `orchestration/prompts.py` — Railway station assistant system prompt (CBE kiosk, IST date context, language preservation, concise speech-friendly responses, never fabricate).
- `orchestration/engine.py` — Main agentic tool-execution loop (`max_iterations=6`) coordinating SessionStore, Nemotron, MCPClient, and Validation.
- `speech/__init__.py` & `speech/tts.py` — Sarvam AI Text-to-Speech client (`https://api.sarvam.ai/text-to-speech`) for passenger-language audio synthesis.

### Existing Files to Modify (Minimally)
- `speech_to_text.py` — Add `POST /api/chat`, `POST /api/session/reset`, `GET /api/health`, and CORS middleware while keeping `/` and `/api/transcribe` intact.
- `static/index.html`, `static/app.js`, `static/styles.css` — Add session ID management, text follow-up input, assistant response display, train option chips, and Sarvam TTS audio playback while preserving existing mic & STT UI.
- `.env.example` & `README.md` — Document NVIDIA NIM, MCP client, and TTS configuration.

---

## 3. Compatibility Considerations & Mitigations
1. **Reasoning tokens in `nemotron-3.5-lightning-30b-a3b`**: Use `max_tokens >= 1024` and strip/ignore `reasoning_content` when generating passenger responses and TTS.
2. **Sarvam TTS language codes & length limits**: Normalize/map `language_code` (default `en-IN` if undetected) and truncate/chunk gracefully if needed; never fail the whole `/api/chat` response if TTS is unavailable (return text + `tts_error: null` / non-fatal warning).
3. **MCP Server availability**: If the MCP server on `:8001` is down, return a friendly passenger message without crashing FastAPI.

---

## 4. Implementation Sequence & Testing Strategy
1. Build `orchestration/config.py`, `orchestration/session_store.py`, `orchestration/nemotron_client.py`, `orchestration/mcp_client.py`.
2. Build `orchestration/validation.py`, `orchestration/prompts.py`, `orchestration/engine.py`.
3. Build `speech/tts.py` and extend `speech_to_text.py` (`/api/chat`, `/api/health`, `/api/session/reset`).
4. Extend `static/` UI for conversational follow-ups and TTS playback.
5. Write unit & integration tests covering all 10 required scenarios (mocked NIM/MCP/TTS) + live smoke verification against real NIM and MCP server.
