"""Tests for Tool C: get_station_board."""

from __future__ import annotations

import httpx
import pytest

from railway_mcp.tools.station_board import run_get_station_board
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_station_board_parses_arrivals_departures_and_missing_platforms(test_settings):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["window_hours"] = request.url.params.get("window_hours")
        return json_response(
            {
                "request_id": "req-sb-1",
                "freshness": {
                    "state": "fresh",
                    "age_seconds": 12,
                    "retrieved_at": "2026-11-29T11:20:00Z",
                    "last_reported_at": "2026-11-29T11:19:48Z",
                    "railcore_cache": "miss",
                },
                "trains": [
                    {
                        "train_number": "12676",
                        "train_name": "Kovai Express",
                        "event_type": "departure",
                        "scheduled_time": "15:15",
                        "estimated_time": "15:20",
                        "delay_minutes": 5,
                        "platform_number": "1",
                        "train_state": "expected",
                        "confidence": 0.9,
                        "last_reported_at": "2026-11-29T11:19:48Z",
                    },
                    {
                        "train_number": "12679",
                        "train_name": "Intercity Express",
                        "event_type": "arrival",
                        "scheduled_time": "16:00",
                        "estimated_time": "16:00",
                        "delay_minutes": 0,
                        "platform_number": None,
                        "train_state": "scheduled",
                        "confidence": 0.7,
                    },
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_get_station_board(
            client, test_settings, station_code="CBE", window_hours=4
        )
    finally:
        await client.aclose()

    assert result["status"] == "success"
    assert captured["path"] == "/v1/stations/CBE/live"
    assert captured["window_hours"] == "4"
    assert result["data"]["count"] == 2
    dep, arr = result["data"]["trains"]
    assert dep["event_type"] == "departure"
    assert dep["platform_number"] == "1"
    assert arr["event_type"] == "arrival"
    assert arr["platform_number"] is None
    assert result["metadata"]["source_age_seconds"] == 12.0
