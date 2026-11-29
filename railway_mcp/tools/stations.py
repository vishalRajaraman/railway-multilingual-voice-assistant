"""Tool A: search_station — resolve station names/codes via RailCore."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from railway_mcp.errors import RailCoreClientError
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.schemas.inputs import SearchStationInput
from railway_mcp.schemas.outputs import MCPToolError, MCPToolMetadata, MCPToolResult


def _extract_station_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = payload.get("stations") or payload.get("results")
    if candidates is None and isinstance(payload.get("data"), dict):
        candidates = payload["data"].get("stations") or payload["data"].get("results")
    elif candidates is None and isinstance(payload.get("data"), list):
        candidates = payload["data"]
    if not isinstance(candidates, list):
        return []
    return [item for item in candidates if isinstance(item, dict)]


def _normalize_station(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "station_code": raw.get("station_code") or raw.get("code"),
        "station_name": raw.get("station_name") or raw.get("name"),
        "display_name": raw.get("display_name"),
        "city": raw.get("city"),
        "state": raw.get("state"),
        "country": raw.get("country"),
        "aliases": raw.get("aliases") if isinstance(raw.get("aliases"), list) else [],
        "is_major": raw.get("is_major"),
        "confidence": raw.get("confidence"),
        "raw": raw,
    }


async def run_search_station(
    client: RailCoreClient,
    *,
    query: str,
    limit: int | None = 5,
) -> dict[str, Any]:
    """Execute ``search_station`` and return the normalized MCP envelope."""
    tool_name = "search_station"
    try:
        parsed = SearchStationInput(query=query, limit=limit)
    except ValidationError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore"),
            error=MCPToolError(
                code="VALIDATION_ERROR",
                message=str(exc.errors()[0]["msg"]),
                retryable=False,
            ),
        ).model_dump()

    try:
        resp = await client.search_stations(query=parsed.query, limit=parsed.limit)
    except RailCoreClientError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore", request_id=exc.request_id),
            error=MCPToolError(code=exc.code, message=exc.message, retryable=exc.retryable),
        ).model_dump()

    raw_stations = _extract_station_list(resp.payload)
    stations = [_normalize_station(item) for item in raw_stations]

    return MCPToolResult(
        tool=tool_name,
        status="success",
        data={
            "query": parsed.query,
            "count": len(stations),
            "ambiguous": len(stations) > 1,
            "stations": stations,
            "raw": resp.payload,
        },
        metadata=MCPToolMetadata(
            source="railcore",
            request_id=resp.request_id,
            retrieved_at=resp.retrieved_at,
            cache_hit=resp.cache_hit,
        ),
        error=None,
    ).model_dump()
