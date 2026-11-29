"""Tool D: get_train_live_status — live running status and CBE stop validation."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from railway_mcp.config import Settings
from railway_mcp.errors import RailCoreClientError
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.schemas.inputs import GetTrainLiveStatusInput
from railway_mcp.schemas.outputs import MCPToolError, MCPToolMetadata, MCPToolResult
from railway_mcp.validation import (
    compute_age_seconds,
    is_cancelled_status,
    is_train_stopping,
    normalize_platform_number,
    validate_platform_evidence,
)


def _find_station_entry(stations: list[dict[str, Any]], target_code: str) -> dict[str, Any] | None:
    target = target_code.strip().upper()
    for entry in stations:
        code = str(entry.get("station_code") or "").strip().upper()
        if code == target:
            return entry
    return None


def _normalize_station_stop(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "station_code": entry.get("station_code"),
        "station_name": entry.get("station_name"),
        "stop_type": entry.get("stop_type"),
        "is_stopping": is_train_stopping(entry),
        "is_diverted": bool(entry.get("is_diverted", False)),
        "eta": entry.get("eta"),
        "etd": entry.get("etd"),
        "scheduled_arrival": entry.get("scheduled_arrival"),
        "scheduled_departure": entry.get("scheduled_departure"),
        "actual_arrival": entry.get("actual_arrival"),
        "actual_departure": entry.get("actual_departure"),
        "has_arrived": entry.get("has_arrived"),
        "has_departed": entry.get("has_departed"),
        "timing_basis": entry.get("timing_basis"),
        "platform_number": normalize_platform_number(entry.get("platform_number")),
        "last_reported_at": entry.get("last_reported_at"),
        "raw": entry,
    }


async def run_get_train_live_status(
    client: RailCoreClient,
    settings: Settings,
    *,
    train_number: str,
    journey_date: str | None = None,
    max_age: int = 0,
) -> dict[str, Any]:
    """Execute ``get_train_live_status`` and return the normalized MCP envelope."""
    tool_name = "get_train_live_status"
    try:
        parsed = GetTrainLiveStatusInput(
            train_number=train_number,
            journey_date=journey_date,
            max_age=max_age,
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
        resp = await client.get_train_live_status(
            train_number=parsed.train_number,
            journey_date=parsed.journey_date,
            max_age=parsed.max_age,
        )
    except RailCoreClientError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore", request_id=exc.request_id),
            error=MCPToolError(code=exc.code, message=exc.message, retryable=exc.retryable),
        ).model_dump()

    payload = resp.payload
    body = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    freshness = body.get("freshness") if isinstance(body.get("freshness"), dict) else {}
    meta_freshness = meta.get("freshness") if isinstance(meta.get("freshness"), dict) else {}

    source_retrieved_at = (
        freshness.get("retrieved_at")
        or meta_freshness.get("retrieved_at")
        or body.get("retrieved_at")
        or resp.retrieved_at
    )
    top_reported_at = freshness.get("last_reported_at") or body.get("last_reported_at")
    top_age = compute_age_seconds(
        explicit_age_seconds=freshness.get("age_seconds"),
        timestamp_iso=top_reported_at,
    )

    raw_stations = body.get("stations") if isinstance(body.get("stations"), list) else []
    stations = [item for item in raw_stations if isinstance(item, dict)]

    origin_code = settings.railway_origin_station
    origin_entry = _find_station_entry(stations, origin_code)

    fully_cancelled, partially_cancelled = is_cancelled_status(
        body.get("status"), body.get("cancellation")
    )

    if origin_entry is not None:
        normalized_origin = _normalize_station_stop(origin_entry)
        station_reported_at = origin_entry.get("last_reported_at") or top_reported_at
        station_diverted = bool(origin_entry.get("is_diverted", False))
        platform_validation = validate_platform_evidence(
            platform_number=origin_entry.get("platform_number"),
            train_stops_at_station=normalized_origin["is_stopping"],
            timing_basis=origin_entry.get("timing_basis"),
            source_age_seconds=freshness.get("age_seconds"),
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=station_reported_at,
            freshness_threshold_seconds=settings.platform_freshness_seconds,
            is_cancelled=fully_cancelled,
        )
    else:
        normalized_origin = None
        station_diverted = bool(body.get("is_diverted", False))
        platform_validation = validate_platform_evidence(
            platform_number=None,
            train_stops_at_station=False,
            timing_basis=None,
            source_age_seconds=freshness.get("age_seconds"),
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=top_reported_at,
            freshness_threshold_seconds=settings.platform_freshness_seconds,
            is_cancelled=fully_cancelled,
        )

    any_diverted = station_diverted or bool(body.get("is_diverted", False)) or any(
        bool(s.get("is_diverted", False)) for s in stations
    )

    return MCPToolResult(
        tool=tool_name,
        status="success",
        data={
            "train_number": body.get("train_number") or parsed.train_number,
            "train_name": body.get("train_name"),
            "journey_date": body.get("journey_date") or body.get("date") or parsed.journey_date,
            "status": body.get("status"),
            "status_text": body.get("status_text"),
            "cancellation": body.get("cancellation"),
            "is_cancelled": fully_cancelled,
            "is_partially_cancelled": partially_cancelled,
            "is_diverted": any_diverted,
            "official_notice": body.get("official_notice"),
            "current_station_code": body.get("current_station_code"),
            "current_station_name": body.get("current_station_name"),
            "next_station_code": body.get("next_station_code"),
            "approaching_station_code": body.get("approaching_station_code"),
            "approaching_station_name": body.get("approaching_station_name"),
            "delay_minutes": body.get("delay_minutes"),
            "confidence": body.get("confidence"),
            "freshness": {
                "state": freshness.get("state"),
                "age_seconds": top_age,
                "retrieved_at": source_retrieved_at,
                "last_reported_at": top_reported_at,
                "railcore_cache": freshness.get("railcore_cache"),
            },
            "kiosk_station": {
                "station_code": origin_code,
                "station_found": origin_entry is not None,
                "is_diverted_at_station": station_diverted,
                "stop": normalized_origin,
                "platform_validation": platform_validation.model_dump(),
            },
            "stations": [_normalize_station_stop(s) for s in stations],
            "raw": payload,
        },
        metadata=MCPToolMetadata(
            source="railcore",
            request_id=resp.request_id,
            retrieved_at=source_retrieved_at,
            source_age_seconds=top_age,
            cache_hit=False,
        ),
        error=None,
    ).model_dump()
