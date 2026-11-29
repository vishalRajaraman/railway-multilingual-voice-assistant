"""Normalized output schemas for the Railway MCP server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PlatformClassification = Literal[
    "EXPECTED",
    "REPORTED",
    "SCHEDULED",
    "UNAVAILABLE",
    "STALE",
    "NOT_STOPPING",
]


class MCPToolMetadata(BaseModel):
    """Standard metadata attached to every MCP tool response."""

    source: str = "railcore"
    request_id: str | None = None
    retrieved_at: str | None = None
    source_age_seconds: float | None = None
    cache_hit: bool | None = None


class MCPToolError(BaseModel):
    """Standard error object for failed MCP tool calls."""

    code: str
    message: str
    retryable: bool = False


class MCPToolResult(BaseModel):
    """Standard normalized envelope returned by all four MCP tools."""

    tool: str
    status: Literal["success", "error"]
    data: dict[str, Any] | None = None
    metadata: MCPToolMetadata = Field(default_factory=MCPToolMetadata)
    error: MCPToolError | None = None


class PlatformValidationResult(BaseModel):
    """Normalized platform evidence and freshness assessment."""

    platform_number: str | None = None
    platform_classification: PlatformClassification
    is_within_freshness_target: bool
    source_age_seconds: float | None = None
    source_retrieved_at: str | None = None
    upstream_reported_at: str | None = None
    train_stops_at_station: bool
    explanation_code: str
    conflict_detected: bool = False
    conflict_details: str | None = None
