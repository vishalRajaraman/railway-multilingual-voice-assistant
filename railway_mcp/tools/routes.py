"""Tool B: search_trains_between_stations — timetable/route search via RailCore."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from railway_mcp.config import Settings
from railway_mcp.errors import RailCoreClientError
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.schemas.inputs import SearchTrainsBetweenStationsInput
from railway_mcp.schemas.outputs import MCPToolError, MCPToolMetadata, MCPToolResult


def _extract_trains(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = payload.get("trains") or payload.get("routes") or payload.get("results")
    if candidates is None and isinstance(payload.get("data"), dict):
        candidates = payload["data"].get("trains") or payload["data"].get("results")
    elif candidates is None and isinstance(payload.get("data"), list):
        candidates = payload["data"]
    if not isinstance(candidates, list):
        return []
    return [item for item in candidates if isinstance(item, dict)]


def _normalize_train_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "train_number": raw.get("train_number") or raw.get("number"),
        "train_name": raw.get("extended_train_name") or raw.get("train_name") or raw.get("name"),
        "short_train_name": raw.get("train_name") or raw.get("name"),
        "from_station": raw.get("from_station_code") or raw.get("from_station") or raw.get("from"),
        "to_station": raw.get("to_station_code") or raw.get("to_station") or raw.get("to"),
        "departure_time": raw.get("departure_time") or raw.get("std"),
        "arrival_time": raw.get("arrival_time") or raw.get("sta"),
        "duration_minutes": raw.get("duration_minutes"),
        "classes": raw.get("classes") if isinstance(raw.get("classes"), list) else raw.get("classes"),
        "running_days": raw.get("running_days"),
        "runs_on_date": raw.get("runs_on_date"),
        # Intentionally never infer live platform from timetable data
        "raw": raw,
    }


async def run_search_trains_between_stations(
    client: RailCoreClient,
    settings: Settings,
    *,
    from_station: str | None = None,
    to_station: str,
    journey_date: str,
    quota: str = "GN",
    match: str = "city",
) -> dict[str, Any]:
    """Execute ``search_trains_between_stations`` and return the normalized MCP envelope."""
    tool_name = "search_trains_between_stations"
    resolved_origin = (from_station or settings.railway_origin_station).strip()
    try:
        parsed = SearchTrainsBetweenStationsInput(
            from_station=resolved_origin,
            to_station=to_station,
            journey_date=journey_date,
            quota=quota,  # type: ignore[arg-type]
            match=match,  # type: ignore[arg-type]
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
        resp = await client.search_trains_between_stations(
            from_station=parsed.from_station,
            to_station=parsed.to_station,
            journey_date=parsed.journey_date,
            quota=parsed.quota,
            match=parsed.match,
        )
    except RailCoreClientError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore", request_id=exc.request_id),
            error=MCPToolError(code=exc.code, message=exc.message, retryable=exc.retryable),
        ).model_dump()

    trains = [_normalize_train_candidate(item) for item in _extract_trains(resp.payload)]

    return MCPToolResult(
        tool=tool_name,
        status="success",
        data={
            "from_station": parsed.from_station,
            "to_station": parsed.to_station,
            "journey_date": parsed.journey_date,
            "timezone": settings.railway_timezone,
            "quota": parsed.quota,
            "match": parsed.match,
            "count": len(trains),
            "trains": trains,
            "raw": resp.payload,
        },
        metadata=MCPToolMetadata(
            source="railcore",
            request_id=resp.request_id,
            retrieved_at=resp.retrieved_at,
            cache_hit=False,
        ),
        error=None,
    ).model_dump()
