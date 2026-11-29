"""Pydantic schemas for Railway MCP tool inputs and normalized outputs."""

from railway_mcp.schemas.inputs import (
    GetStationBoardInput,
    GetTrainLiveStatusInput,
    SearchStationInput,
    SearchTrainsBetweenStationsInput,
)
from railway_mcp.schemas.outputs import (
    MCPToolError,
    MCPToolMetadata,
    MCPToolResult,
    PlatformValidationResult,
)

__all__ = [
    "GetStationBoardInput",
    "GetTrainLiveStatusInput",
    "MCPToolError",
    "MCPToolMetadata",
    "MCPToolResult",
    "PlatformValidationResult",
    "SearchStationInput",
    "SearchTrainsBetweenStationsInput",
]
