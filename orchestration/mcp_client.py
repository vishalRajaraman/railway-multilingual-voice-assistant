"""MCP Client connecting the orchestrator to the Railway MCP server over Streamable HTTP."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from orchestration.config import OrchestratorSettings
from railway_mcp.errors import scrub_secrets

logger = logging.getLogger(__name__)


class MCPClientError(Exception):
    """Error raised when communicating with the Railway MCP server."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DiscoveredTool:
    """Schema of a tool discovered from the MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert MCP tool schema to OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema or {"type": "object", "properties": {}},
            },
        }


class RailwayMCPClient:
    """Stateless client wrapper over the official MCP Streamable HTTP transport."""

    def __init__(self, settings: OrchestratorSettings) -> None:
        self._settings = settings
        self._cached_tools: list[DiscoveredTool] | None = None

    def _headers(self) -> dict[str, str]:
        if self._settings.mcp_auth_token:
            return {"Authorization": f"Bearer {self._settings.mcp_auth_token}"}
        return {}

    def _build_http_client(self) -> httpx.AsyncClient:
        host = (urlparse(self._settings.mcp_server_url).hostname or "").lower()
        is_local = host in {"127.0.0.1", "localhost", "0.0.0.0", "::1"}
        return httpx.AsyncClient(
            headers=self._headers(),
            timeout=httpx.Timeout(self._settings.mcp_timeout_seconds),
            trust_env=not is_local,
        )

    async def list_tools(self, *, force_refresh: bool = False) -> list[DiscoveredTool]:
        if self._cached_tools is not None and not force_refresh:
            return self._cached_tools

        try:
            async with self._build_http_client() as http_client:
                async with streamable_http_client(
                    self._settings.mcp_server_url,
                    http_client=http_client,
                ) as (read_stream, write_stream, _):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        result = await session.list_tools()
                        discovered = [
                            DiscoveredTool(
                                name=tool.name,
                                description=tool.description or "",
                                input_schema=dict(tool.inputSchema or {}),
                            )
                            for tool in result.tools
                        ]
                        self._cached_tools = discovered
                        return discovered
        except Exception as exc:
            safe = scrub_secrets(
                str(exc),
                secrets=(self._settings.mcp_auth_token, self._settings.nvidia_api_key),
            )
            logger.warning("mcp_list_tools_failed", extra={"detail": safe})
            raise MCPClientError(
                "MCP_UNAVAILABLE",
                "Railway data service (MCP) is temporarily unavailable.",
            ) from exc

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a discovered MCP tool and return its structured JSON result."""
        tools = await self.list_tools()
        valid_names = {t.name for t in tools}
        if name not in valid_names:
            raise MCPClientError(
                "MCP_TOOL_NOT_FOUND",
                f"Requested tool {name!r} is not available on the MCP server.",
            )

        logger.info("mcp_call_tool_start tool=%s args=%s", name, arguments)
        try:
            async with self._build_http_client() as http_client:
                async with streamable_http_client(
                    self._settings.mcp_server_url,
                    http_client=http_client,
                ) as (read_stream, write_stream, _):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        result = await session.call_tool(name, arguments=arguments)
        except Exception as exc:
            safe = scrub_secrets(
                str(exc),
                secrets=(self._settings.mcp_auth_token, self._settings.nvidia_api_key),
            )
            logger.warning("mcp_call_tool_failed", extra={"tool": name, "detail": safe})
            raise MCPClientError(
                "MCP_CALL_FAILED",
                "Could not retrieve live railway information from the MCP service.",
            ) from exc

        if isinstance(result.structuredContent, dict):
            return result.structuredContent

        for item in result.content:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    pass

        raise MCPClientError(
            "MCP_INVALID_RESPONSE",
            "Received an unexpected response format from the railway MCP service.",
        )

    async def check_health(self) -> bool:
        """Return True if the MCP server responds to tool discovery."""
        try:
            tools = await self.list_tools(force_refresh=True)
            return len(tools) > 0
        except MCPClientError:
            return False
