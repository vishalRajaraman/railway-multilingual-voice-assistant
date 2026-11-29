"""Tests for error mapping, bounded retries, Retry-After, and secret scrubbing."""

from __future__ import annotations

import logging

import httpx
import pytest

from railway_mcp.config import Settings
from railway_mcp.errors import RailCoreClientError, scrub_secrets
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.tools.stations import run_search_station
from railway_mcp.tools.train_status import run_get_train_live_status
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_invalid_api_key_maps_safely_without_retry(test_settings):
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return json_response(
            {"error": {"code": "INVALID_API_KEY", "message": "Invalid key"}},
            status_code=401,
        )

    client = make_mock_client(test_settings, handler, max_retries=1)
    try:
        result = await run_search_station(client, query="Madurai")
    finally:
        await client.aclose()

    assert attempts == 1
    assert result["status"] == "error"
    assert result["error"]["code"] == "INVALID_API_KEY"
    assert result["error"]["retryable"] is False
    assert test_settings.railcore_key not in str(result)


@pytest.mark.asyncio
async def test_missing_scope_maps_correctly(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {"error": {"code": "SCOPE_MISSING", "message": "Missing live:read"}},
            status_code=403,
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    assert result["status"] == "error"
    assert result["error"]["code"] == "SCOPE_MISSING"
    assert result["error"]["retryable"] is False


@pytest.mark.asyncio
async def test_rate_limiting_respects_retry_after(test_settings):
    attempts = 0
    recorded_sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return json_response(
                {"error": {"code": "RATE_LIMITED"}},
                status_code=429,
                headers={"Retry-After": "2"},
            )
        return json_response({"stations": [{"station_code": "MDU", "station_name": "Madurai"}]})

    client = RailCoreClient(
        test_settings,
        transport=httpx.MockTransport(handler),
        max_retries=1,
        max_retry_delay_seconds=5.0,
        sleep_fn=fake_sleep,
    )
    try:
        result = await run_search_station(client, query="Madurai")
    finally:
        await client.aclose()

    assert attempts == 2
    assert recorded_sleeps == [2.0]
    assert result["status"] == "success"


@pytest.mark.asyncio
async def test_transient_timeout_gets_bounded_retry(test_settings):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("Timed out", request=request)

    client = make_mock_client(test_settings, handler, max_retries=1)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    # Initial attempt + 1 bounded retry = 2 total
    assert attempts == 2
    assert result["status"] == "error"
    assert result["error"]["code"] == "UPSTREAM_TIMEOUT"
    assert result["error"]["retryable"] is True


@pytest.mark.asyncio
async def test_missing_api_key_fails_with_safe_configuration_error():
    settings = Settings(railcore_key=None)
    client = make_mock_client(settings, lambda _r: json_response({}))
    try:
        result = await run_search_station(client, query="CBE")
    finally:
        await client.aclose()

    assert result["status"] == "error"
    assert result["error"]["code"] == "MISSING_API_KEY"
    assert result["error"]["retryable"] is False


@pytest.mark.asyncio
async def test_signed_plan_without_secret_fails_clearly():
    settings = Settings(railcore_key="some-key", railcore_plan="growth", railcore_signing_secret=None)
    client = make_mock_client(settings, lambda _r: json_response({}))
    try:
        with pytest.raises(RailCoreClientError) as exc_info:
            await client.search_stations(query="CBE")
    finally:
        await client.aclose()

    assert exc_info.value.code == "CONFIGURATION_ERROR"


@pytest.mark.asyncio
async def test_no_secret_appears_in_logs_or_tool_results(test_settings, caplog):
    secret = test_settings.railcore_key
    assert secret is not None

    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {"error": {"code": "INVALID_API_KEY", "message": f"Bad key {secret}"}},
            status_code=401,
        )

    client = make_mock_client(test_settings, handler)
    with caplog.at_level(logging.DEBUG):
        try:
            result = await run_search_station(client, query="CBE")
        finally:
            await client.aclose()

    assert secret not in str(result)
    assert secret not in caplog.text
    assert secret not in repr(test_settings)
    assert "[REDACTED]" in scrub_secrets(f"X-RailCore-Key: {secret}", secrets=(secret,))
