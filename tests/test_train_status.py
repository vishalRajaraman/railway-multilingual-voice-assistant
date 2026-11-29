"""Tests for Tool D: get_train_live_status."""

from __future__ import annotations

import httpx
import pytest

from railway_mcp.tools.train_status import run_get_train_live_status
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_train_status_finds_exact_cbe_entry_and_overnight_date(test_settings):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        return json_response(
            {
                "request_id": "req-ts-1",
                "train_number": "12678",
                "train_name": "Ernakulam Intercity",
                "journey_date": "2026-11-28",
                "status": "running",
                "status_text": "Running late by 10 mins",
                "delay_minutes": 10,
                "current_station_code": "PTJ",
                "next_station_code": "CBE",
                "freshness": {
                    "state": "fresh",
                    "age_seconds": 18,
                    "retrieved_at": "2026-11-29T11:20:00Z",
                    "last_reported_at": "2026-11-29T11:19:42Z",
                    "railcore_cache": "miss",
                },
                "stations": [
                    {"station_code": "ERS", "is_stopping": True, "platform_number": "4"},
                    {
                        "station_code": "CBE",
                        "stop_type": "booked",
                        "is_stopping": True,
                        "is_diverted": False,
                        "eta": "16:40",
                        "etd": "16:45",
                        "timing_basis": "estimated",
                        "platform_number": "2",
                        "last_reported_at": "2026-11-29T11:19:42Z",
                    },
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(
            client,
            test_settings,
            train_number="12678",
            journey_date="2026-11-28",
            max_age=0,
        )
    finally:
        await client.aclose()

    assert result["status"] == "success"
    assert captured["path"] == "/v1/trains/12678/live"
    assert captured["params"] == {"date": "2026-11-28", "max_age": "0"}
    assert result["data"]["journey_date"] == "2026-11-28"
    kiosk = result["data"]["kiosk_station"]
    assert kiosk["station_code"] == "CBE"
    assert kiosk["station_found"] is True
    pv = kiosk["platform_validation"]
    assert pv["platform_number"] == "2"
    assert pv["platform_classification"] == "EXPECTED"
    assert pv["is_within_freshness_target"] is True


@pytest.mark.asyncio
async def test_fully_cancelled_train_rejected_for_platform_guidance(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "train_number": "12678",
                "status": "cancelled",
                "cancellation": {"type": "fully_cancelled", "is_cancelled": True},
                "freshness": {"age_seconds": 5, "retrieved_at": "2026-11-29T11:20:00Z"},
                "stations": [
                    {"station_code": "CBE", "is_stopping": True, "platform_number": "3"}
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    assert result["data"]["is_cancelled"] is True
    pv = result["data"]["kiosk_station"]["platform_validation"]
    assert pv["platform_number"] is None
    assert pv["platform_classification"] == "UNAVAILABLE"
    assert pv["explanation_code"] == "TRAIN_CANCELLED"


@pytest.mark.asyncio
async def test_partial_cancellation_represented_accurately(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "train_number": "12678",
                "status": "partially_cancelled",
                "cancellation": {"type": "partially_cancelled", "is_partially_cancelled": True},
                "freshness": {"age_seconds": 10, "retrieved_at": "2026-11-29T11:20:00Z"},
                "stations": [
                    {"station_code": "CBE", "is_stopping": True, "platform_number": "1"}
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    assert result["data"]["is_cancelled"] is False
    assert result["data"]["is_partially_cancelled"] is True


@pytest.mark.asyncio
async def test_diverted_train_represented_accurately(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "train_number": "12678",
                "status": "running",
                "freshness": {"age_seconds": 10, "retrieved_at": "2026-11-29T11:20:00Z"},
                "stations": [
                    {
                        "station_code": "CBE",
                        "is_stopping": True,
                        "is_diverted": True,
                        "platform_number": "5",
                    }
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    assert result["data"]["is_diverted"] is True
    assert result["data"]["kiosk_station"]["is_diverted_at_station"] is True


@pytest.mark.asyncio
async def test_passing_train_at_cbe_gets_no_platform(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "train_number": "12678",
                "status": "running",
                "freshness": {"age_seconds": 5, "retrieved_at": "2026-11-29T11:20:00Z"},
                "stations": [
                    {
                        "station_code": "CBE",
                        "stop_type": "passing",
                        "is_stopping": False,
                        "platform_number": "1",
                    }
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_train_live_status(client, test_settings, train_number="12678")
    finally:
        await client.aclose()

    pv = result["data"]["kiosk_station"]["platform_validation"]
    assert pv["train_stops_at_station"] is False
    assert pv["platform_number"] is None
    assert pv["platform_classification"] == "NOT_STOPPING"
