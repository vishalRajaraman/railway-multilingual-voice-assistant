"""Tool E: search_train — resolve train names/numbers via RailCore."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from railway_mcp.errors import RailCoreClientError
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.schemas.inputs import SearchTrainInput
from railway_mcp.schemas.outputs import MCPToolError, MCPToolMetadata, MCPToolResult


def _extract_train_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = payload.get("results") or payload.get("trains")
    if candidates is None and isinstance(payload.get("data"), dict):
        candidates = payload["data"].get("results") or payload["data"].get("trains")
    elif candidates is None and isinstance(payload.get("data"), list):
        candidates = payload["data"]
    if not isinstance(candidates, list):
        return []
    return [item for item in candidates if isinstance(item, dict)]


def _normalize_train(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "train_number": str(raw.get("train_number") or "").strip(),
        "train_name": raw.get("train_name") or raw.get("name"),
        "display_name": raw.get("display_name"),
        "source_station_code": raw.get("source_station_code"),
        "destination_station_code": raw.get("destination_station_code"),
        "train_type": raw.get("train_type"),
        "running_days": raw.get("running_days") if isinstance(raw.get("running_days"), list) else [],
        "raw": raw,
    }


async def run_search_train(
    client: RailCoreClient,
    *,
    query: str,
    limit: int | None = 5,
) -> dict[str, Any]:
    """Execute ``search_train`` and return the normalized MCP envelope."""
    tool_name = "search_train"
    try:
        parsed = SearchTrainInput(query=query, limit=limit)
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
        resp = await client.search_trains(query=parsed.query, limit=parsed.limit)
    except RailCoreClientError as exc:
        return MCPToolResult(
            tool=tool_name,
            status="error",
            data=None,
            metadata=MCPToolMetadata(source="railcore", request_id=exc.request_id),
            error=MCPToolError(code=exc.code, message=exc.message, retryable=exc.retryable),
        ).model_dump()

    raw_trains = _extract_train_list(resp.payload)
    trains = [_normalize_train(item) for item in raw_trains]

    return MCPToolResult(
        tool=tool_name,
        status="success",
        data={
            "query": parsed.query,
            "count": len(trains),
            "ambiguous": len(trains) > 1,
            "trains": trains,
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
