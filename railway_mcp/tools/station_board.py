"""Tool C: get_station_board — live station arrival/departure board via RailCore."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from railway_mcp.config import Settings
from railway_mcp.errors import RailCoreClientError
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.schemas.inputs import GetStationBoardInput
from railway_mcp.schemas.outputs import MCPToolError, MCPToolMetadata, MCPToolResult
from railway_mcp.validation import compute_age_seconds, normalize_platform_number


def _extract_board_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("trains", "board", "entries", "services", "departures", "arrivals"):
        val = payload.get(key)
        if isinstance(val, list):
            return [item for item in val if isinstance(item, dict)]
    if isinstance(payload.get("data"), dict):
        return _extract_board_entries(payload["data"])
    return []


def _normalize_board_entry(raw: dict[str, Any]) -> dict[str, Any]:
    delay = raw.get("delay_minutes")
    if delay is None:
        delay = raw.get("departure_delay_minutes")
    if delay is None:
        delay = raw.get("arrival_delay_minutes")
    if delay is None:
        delay = raw.get("delay")

    return {
        "train_number": raw.get("train_number") or raw.get("number"),
        "train_name": raw.get("extended_train_name") or raw.get("train_name") or raw.get("name"),
        "short_train_name": raw.get("train_name") or raw.get("name"),
        "source_station_code": raw.get("source_station_code"),
        "source_station_name": raw.get("source_station_name"),
        "destination_station_code": raw.get("destination_station_code"),
        "destination_station_name": raw.get("destination_station_name"),
        "event_type": raw.get("event_type") or raw.get("type") or raw.get("movement_type") or raw.get("stop_type"),
        "scheduled_time": (
            raw.get("scheduled_time")
            or raw.get("scheduled_departure")
            or raw.get("scheduled_arrival")
            or raw.get("sta")
            or raw.get("std")
        ),
        "estimated_time": (
            raw.get("estimated_time")
            or raw.get("estimated_departure")
            or raw.get("estimated_arrival")
            or raw.get("eta")
            or raw.get("etd")
        ),
        "expected_time": raw.get("expected_time"),
        "reported_time": raw.get("reported_time") or raw.get("actual_time"),
        "delay_minutes": delay,
        "platform_number": normalize_platform_number(raw.get("platform_number") or raw.get("platform")),
        "platform_basis": raw.get("platform_basis"),
        "train_state": raw.get("train_state") or raw.get("state") or raw.get("status"),
        "confidence": raw.get("confidence"),
        "last_reported_at": raw.get("last_reported_at") or raw.get("reported_at"),
        "raw": raw,
    }


async def run_get_station_board(
    client: RailCoreClient,
    settings: Settings,
    *,
    station_code: str | None = None,
    window_hours: int = 4,
) -> dict[str, Any]:
    """Execute ``get_station_board`` and return the normalized MCP envelope."""
    tool_name = "get_station_board"
    resolved_station = (station_code or settings.railway_origin_station).strip()
    try:
        parsed = GetStationBoardInput(
            station_code=resolved_station,
            window_hours=window_hours,
        )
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
        resp = await client.get_station_board(
            station_code=parsed.station_code,
            window_hours=parsed.window_hours,
        )
    except RailCoreClientError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore", request_id=exc.request_id),
            error=MCPToolError(code=exc.code, message=exc.message, retryable=exc.retryable),
        ).model_dump()

    body = resp.payload.get("data") if isinstance(resp.payload.get("data"), dict) else resp.payload
    meta = resp.payload.get("meta") if isinstance(resp.payload.get("meta"), dict) else {}
    freshness = body.get("freshness") if isinstance(body.get("freshness"), dict) else {}
    meta_freshness = meta.get("freshness") if isinstance(meta.get("freshness"), dict) else {}
    source_retrieved_at = (
        freshness.get("retrieved_at")
        or meta_freshness.get("retrieved_at")
        or body.get("retrieved_at")
        or resp.retrieved_at
    )
    upstream_reported_at = freshness.get("last_reported_at") or body.get("last_reported_at")
    source_age = compute_age_seconds(
        explicit_age_seconds=freshness.get("age_seconds"),
        timestamp_iso=upstream_reported_at,
    )

    entries = [_normalize_board_entry(item) for item in _extract_board_entries(resp.payload)]

    return MCPToolResult(
        tool=tool_name,
        status="success",
        data={
            "station_code": parsed.station_code,
            "window_hours": parsed.window_hours,
            "count": len(entries),
            "trains": entries,
            "freshness": {
                "state": freshness.get("state"),
                "age_seconds": source_age,
                "retrieved_at": source_retrieved_at,
                "last_reported_at": upstream_reported_at,
                "railcore_cache": freshness.get("railcore_cache"),
            },
            "raw": resp.payload,
        },
        metadata=MCPToolMetadata(
            source="railcore",
            request_id=resp.request_id,
            retrieved_at=source_retrieved_at,
            source_age_seconds=source_age,
            cache_hit=False,
        ),
        error=None,
    ).model_dump()
