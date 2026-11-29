# Backend Orchestration Integration Contract

This document defines the boundary between the **backend orchestrator** (which owns Sarvam STT, NVIDIA Nemotron/NIM, passenger session state, and Sarvam TTS) and the **Railway MCP server** (`railway_mcp`).

> **Architecture Rule:** Nemotron must **never** call RailCore directly. The backend orchestrator is the MCP client: it invokes the four atomic MCP tools, validates/reconciles results, and passes only structured, validated facts to Nemotron.

---

## 1. Connection & Authentication

- **Endpoint:** `https://<mcp-host>/mcp` (local: `http://127.0.0.1:8001/mcp`)
- **Health Check:** `GET /health`
- **Transport:** Streamable HTTP (`stateless_http=True`, `json_response=True`)
- **Authentication:** Service-to-service Bearer token when `MCP_AUTH_TOKEN` is configured:
  ```http
  Authorization: Bearer <MCP_AUTH_TOKEN>
  ```

### Example Python MCP Client

```python
import asyncio
import os
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def call_railway_tool(tool_name: str, arguments: dict) -> dict:
    mcp_url = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp")
    mcp_token = os.getenv("MCP_AUTH_TOKEN")
    headers = {"Authorization": f"Bearer {mcp_token}"} if mcp_token else {}

    async with streamablehttp_client(mcp_url, headers=headers) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.structuredContent or {}
```

---

## 2. Standard Normalized Tool Envelope

All four tools return:

```json
{
  "tool": "get_train_live_status",
  "status": "success",
  "data": {},
  "metadata": {
    "source": "railcore",
    "request_id": "req-123",
    "retrieved_at": "2026-11-29T11:20:00Z",
    "source_age_seconds": 12.0,
    "cache_hit": false
  },
  "error": null
}
```

On failure:

```json
{
  "tool": "get_train_live_status",
  "status": "error",
  "data": null,
  "metadata": {
    "source": "railcore",
    "request_id": "req-123"
  },
  "error": {
    "code": "UPSTREAM_TIMEOUT",
    "message": "Live railway data request timed out.",
    "retryable": true
  }
}
```

---

## 3. Isolated Passenger Session State (Owned by Backend Orchestrator)

The MCP server is **stateless** with respect to passengers. Each kiosk session in the backend orchestrator must maintain isolated state:

```json
{
  "session_id": "unique-session-id",
  "language_code": "ta-IN",
  "origin_station": "CBE",
  "destination_station": null,
  "conversation_stage": "awaiting_destination",
  "candidate_trains": [],
  "selected_train": null,
  "last_tool_results": {},
  "last_question": null
}
```

---

## 4. Expected Passenger Workflow (Orchestrator Sequence)

1. Kiosk origin is `CBE`.
2. Resolve passenger destination via `search_station` if canonical code is unknown.
3. If `data.ambiguous` is `true` (multiple plausible matches), ask the passenger to clarify.
4. Call `search_trains_between_stations` from `CBE` to the destination on the relevant `Asia/Kolkata` date.
5. Call `get_station_board` for `CBE`.
6. Match candidate trains by `train_number`.
7. Exclude cancelled, already-departed, or non-running trains (`running_days` / `runs_on_date`).
8. If 0 suitable trains remain, inform the passenger no suitable service was found.
9. If 1 suitable train remains, select it automatically.
10. If multiple suitable trains remain, ask the passenger to choose (never silently pick the earliest).
11. Store candidate list and selection in backend session state.
12. Once selected, call `get_train_live_status` (`max_age=0`).
13. Check `kiosk_station.platform_validation` (stop status, `is_cancelled`, `is_diverted`, `is_within_freshness_target`, and reconcile against `get_station_board` via `reconcile_board_and_status`).
14. Pass **only** validated structured facts to NVIDIA Nemotron (never raw RailCore credentials or unvalidated guesses).
15. Nemotron generates a concise reply in `language_code`.
16. Sarvam TTS speaks the response.
