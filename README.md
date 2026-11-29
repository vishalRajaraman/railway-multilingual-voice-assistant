# Railway Multilingual Voice Assistant & Railway MCP Server

A voice-first Indian Railway Station Assistant (initial kiosk: **Coimbatore Junction / `CBE`**, timezone **`Asia/Kolkata`**).

This repository contains:
1. **Voice & Speech Test App** ([speech_to_text.py](file:///c:/Users/Arjun%20R/OneDrive/Desktop/railway/speech_to_text.py), `static/`) — FastAPI frontend + Sarvam AI `saaras:v4` STT endpoint (`/api/transcribe`).
2. **Railway MCP Server** (`railway_mcp/`) — Stateless, Streamable HTTP MCP server exposing four atomic railway-data tools backed by the **RailCore** API.

> **Disclaimer:** RailCore (`https://ir.railcore.tech/v1`) is an independent developer API and is **not affiliated with Indian Railways or IRCTC**.

---

## Architecture

```mermaid
flowchart LR
    P["Passenger (Kiosk)"] -->|Speech| STT["Sarvam STT (saaras:v4)"]
    STT -->|Transcript + language_code| ORCH["Backend Orchestrator (Session Owner)"]
    ORCH <-->|Reasoning| NIM["NVIDIA Nemotron (NIM)"]
    ORCH <-->|"Streamable HTTP (/mcp) + Bearer Auth"| MCP["Railway MCP Server (railway_mcp)"]
    MCP <-->|"HTTPS + X-RailCore-Key"| RC["RailCore API (ir.railcore.tech/v1)"]
    ORCH -->|Concise Reply| TTS["Sarvam TTS"]
    TTS -->|Audio| P
```

### What the MCP Server Does
- Exposes 4 atomic railway-data tools over **Streamable HTTP** (`stateless_http=True`).
- Keeps `RAILCORE_KEY` and `RAILCORE_SIGNING_SECRET` strictly server-side.
- Enforces central **30-second platform freshness** and evidence classification (`EXPECTED`, `REPORTED`, `SCHEDULED`, `UNAVAILABLE`, `STALE`, `NOT_STOPPING`).
- Maps RailCore errors consistently with bounded retries (max 1 retry for transient errors, respecting `Retry-After`).

### What the MCP Server Deliberately Does NOT Do
- Does **not** manage passenger conversation history, selected train state, language state, or session memory.
- Does **not** expose a composite "whole-journey" tool.
- Does **not** call Nemotron, Sarvam STT, or Sarvam TTS.

---

## MCP Tools

| Tool Name | RailCore Endpoint | Verified Scope | Purpose |
| :--- | :--- | :--- | :--- |
| `search_station` | `GET /v1/stations/search` | `stations:read` | Resolve station name/city/code/alias into canonical records (30-day reference cache). |
| `search_trains_between_stations` | `GET /v1/routes/trains` | `routes:read` *(verify in RailCore dashboard)* | Find timetable/route candidates between two stations on an IST date. |
| `get_station_board` | `GET /v1/stations/{station_code}/live` | `live:read` *(verify in RailCore dashboard)* | Retrieve live arrival/departure board for a station within `window_hours`. |
| `get_train_live_status` | `GET /v1/trains/{train_number}/live` | `live:read` | Retrieve live running status, cancellation/diversion flags, and validated CBE platform evidence. |

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for full input/output schemas, MCP client examples, and the 16-step orchestrator workflow.

---

## Platform Data Limitations

- RailCore documents `platform_number` as an **expected platform** that can change at short notice.
- The MCP server **never** labels an expected platform as "officially confirmed" unless upstream evidence explicitly supports it.
- The **30-second freshness target** (`PLATFORM_FRESHNESS_SECONDS=30`) is an application-level acceptance check (`age <= 30s`), not a guarantee that Indian Railways published an announcement within 30 seconds.
- Missing platforms remain `UNAVAILABLE`, passing trains are marked `NOT_STOPPING`, and conflicting board vs. train-status platforms are withheld.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

- `RAILCORE_BASE_URL` — Default `https://ir.railcore.tech/v1`
- `RAILCORE_KEY` — Your RailCore API key (create in the RailCore developer dashboard; never commit it).
- `RAILCORE_PLAN` — `free` (default), `starter`, `growth`, `scale`, or `enterprise`.
- `RAILCORE_SIGNING_SECRET` — Required only if using a signed plan (`growth`/`scale`/`enterprise`) with a verified `RequestSigner`.
- `RAILCORE_TIMEOUT_SECONDS` — HTTP timeout in seconds (default `20`).
- `RAILWAY_ORIGIN_STATION` — Kiosk station code (default `CBE`).
- `RAILWAY_TIMEZONE` — Default `Asia/Kolkata`.
- `PLATFORM_FRESHNESS_SECONDS` — Freshness threshold (default `30`).
- `MCP_HOST` / `MCP_PORT` — Bind host/port (default `0.0.0.0:8001`).
- `MCP_AUTH_TOKEN` — Bearer token for service-to-service MCP authentication.
- `MCP_PUBLIC_URL` — Optional public HTTPS URL for OAuth protected resource metadata.

---

## Running Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Railway MCP Server
```bash
python -m railway_mcp.server
```
- MCP Streamable HTTP endpoint: `http://127.0.0.1:8001/mcp`
- Health check endpoint: `http://127.0.0.1:8001/health`

### 3. Start the Existing Voice/STT App (Unchanged)
```bash
uvicorn speech_to_text:app --reload --port 8000
```

---

## Running Tests

### Automated Unit Tests (Mocked RailCore, No Live API Calls)
```bash
pytest -v
```

### Optional Manual Live Check (Requires Real `RAILCORE_KEY`)
```bash
python tests/manual_live_check.py
```

---

## Cloud Deployment & Security Considerations

- **HTTPS**: Terminate TLS in front of `uvicorn` (e.g., reverse proxy / cloud ingress) so `MCP_AUTH_TOKEN` and payloads are encrypted in transit.
- **Authentication**: Always set `MCP_AUTH_TOKEN` in cloud environments so `/mcp` rejects unauthenticated callers with `401`.
- **Secrets**: Inject `RAILCORE_KEY` and `MCP_AUTH_TOKEN` via cloud secret manager / environment variables; never expose them to `static/` or browser code.
- **Health & Graceful Shutdown**: Use `GET /health` for readiness/liveness probes; `uvicorn` handles `SIGINT`/`SIGTERM` and closes the `httpx.AsyncClient` cleanly via FastMCP lifespan.
