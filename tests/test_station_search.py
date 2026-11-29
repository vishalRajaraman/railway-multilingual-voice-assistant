"""Tests for Tool A: search_station."""

from __future__ import annotations

import httpx
import pytest

from railway_mcp.tools.stations import run_search_station
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_station_search_returns_canonical_records(test_settings):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["q"] = request.url.params.get("q")
        captured["limit"] = request.url.params.get("limit")
        captured["key_header"] = request.headers.get("X-RailCore-Key")
        return json_response(
            {
                "request_id": "req-st-1",
                "stations": [
                    {
                        "station_code": "MDU",
                        "station_name": "Madurai Junction",
                        "display_name": "Madurai Junction (MDU)",
                        "city": "Madurai",
                        "state": "Tamil Nadu",
                        "country": "IN",
                        "aliases": ["Madurai"],
                        "is_major": True,
                        "confidence": 0.99,
                    }
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_search_station(client, query="Madurai", limit=5)
    finally:
        await client.aclose()

    assert result["status"] == "success"
    assert result["tool"] == "search_station"
    assert captured["path"] == "/v1/stations/search"
    assert captured["q"] == "Madurai"
    assert captured["limit"] == "5"
    assert captured["key_header"] == test_settings.railcore_key
    assert result["data"]["count"] == 1
    assert result["data"]["ambiguous"] is False
    station = result["data"]["stations"][0]
    assert station["station_code"] == "MDU"
    assert station["station_name"] == "Madurai Junction"
    assert station["confidence"] == 0.99


@pytest.mark.asyncio
async def test_empty_station_query_is_rejected(test_settings):
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return json_response({})

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_search_station(client, query="   ", limit=5)
    finally:
        await client.aclose()

    assert called is False
    assert result["status"] == "error"
    assert result["error"]["code"] == "VALIDATION_ERROR"
    assert result["error"]["retryable"] is False


@pytest.mark.asyncio
async def test_ambiguous_station_matches_are_preserved(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "stations": [
                    {"station_code": "CBE", "station_name": "Coimbatore Junction", "confidence": 0.92},
                    {"station_code": "CBF", "station_name": "Coimbatore North", "confidence": 0.78},
                ]
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_search_station(client, query="Coimbatore", limit=5)
    finally:
        await client.aclose()

    assert result["status"] == "success"
    assert result["data"]["ambiguous"] is True
    assert result["data"]["count"] == 2
    assert [s["station_code"] for s in result["data"]["stations"]] == ["CBE", "CBF"]
    assert result["data"]["stations"][0]["confidence"] == 0.92
    assert result["data"]["stations"][1]["confidence"] == 0.78


@pytest.mark.asyncio
async def test_station_search_uses_reference_cache(test_settings):
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return json_response({"stations": [{"station_code": "MDU", "station_name": "Madurai Junction"}]})

    client = make_mock_client(test_settings, handler)
    try:
        first = await run_search_station(client, query="Madurai", limit=5)
        second = await run_search_station(client, query="madurai", limit=5)
    finally:
        await client.aclose()

    assert call_count == 1
    assert first["metadata"]["cache_hit"] is False
    assert second["metadata"]["cache_hit"] is True
