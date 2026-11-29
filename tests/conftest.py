"""Shared pytest fixtures for mocked RailCore HTTP tests."""

from __future__ import annotations

from typing import Any, Callable

import httpx
import pytest

from railway_mcp.config import Settings
from railway_mcp.railcore_client import RailCoreClient


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        railcore_base_url="https://ir.railcore.tech/v1",
        railcore_key="test-railcore-secret-key-do-not-leak",
        railcore_plan="free",
        railcore_signing_secret=None,
        railcore_timeout_seconds=5.0,
        railway_origin_station="CBE",
        railway_timezone="Asia/Kolkata",
        platform_freshness_seconds=30,
        station_cache_ttl_seconds=3600,
        mcp_host="127.0.0.1",
        mcp_port=8001,
        mcp_auth_token="test-mcp-bearer-token",
    )


def make_mock_client(
    settings: Settings,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    max_retries: int = 1,
) -> RailCoreClient:
    async def noop_sleep(_seconds: float) -> None:
        return None

    transport = httpx.MockTransport(handler)
    return RailCoreClient(
        settings,
        transport=transport,
        max_retries=max_retries,
        max_retry_delay_seconds=0.01,
        sleep_fn=noop_sleep,
    )


def json_response(
    payload: dict[str, Any],
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload, headers=headers)
