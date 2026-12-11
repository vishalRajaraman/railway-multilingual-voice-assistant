"""Tool A: search_station — resolve station names/codes via RailCore."""

from __future__ import annotations

import re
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


def _norm_station_text(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def _filter_relevant_stations(
    stations: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """Keep stations in the queried city or exact station name/code, dropping unrelated phonetic matches."""
    if len(stations) <= 1:
        return stations

    q_norm = _norm_station_text(query)
    if not q_norm:
        return stations

    code_matches = [
        st for st in stations if _norm_station_text(st.get("station_code")) == q_norm
    ]
    if code_matches:
        return code_matches

    city_matches = [
        st
        for st in stations
        if st.get("city")
        and (
            _norm_station_text(st.get("city")) == q_norm
            or (len(q_norm) >= 4 and q_norm in _norm_station_text(st.get("city")))
        )
    ]
    if city_matches:
        return city_matches

    exact_name_matches = [
        st
        for st in stations
        if _norm_station_text(st.get("station_name")) == q_norm
        or _norm_station_text(st.get("display_name")) == q_norm
        or any(_norm_station_text(alias) == q_norm for alias in (st.get("aliases") or []))
    ]
    if exact_name_matches:
        return exact_name_matches

    return stations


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
    stations = _filter_relevant_stations(
        [_normalize_station(item) for item in raw_stations],
        parsed.query,
    )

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
