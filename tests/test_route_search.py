"""Tests for Tool B: search_trains_between_stations."""

from __future__ import annotations

import httpx
import pytest

from railway_mcp.tools.routes import run_search_trains_between_stations
from railway_mcp.validation import current_ist_date
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_cbe_to_mdu_route_search_maps_parameters(test_settings):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        return json_response(
            {
                "request_id": "req-rt-1",
                "trains": [
                    {
                        "train_number": "16618",
                        "train_name": "Coimbatore - Rameswaram Express",
                        "departure_time": "19:45",
                        "arrival_time": "00:30",
                        "duration_minutes": 285,
                        "classes": ["SL", "3A", "2A"],
                        "running_days": ["Tue", "Fri"],
                        "runs_on_date": True,
                    },
                    {
                        "train_number": "22668",
                        "train_name": "Coimbatore - Nagercoil SF Express",
                        "departure_time": "20:30",
                        "arrival_time": "01:15",
                        "duration_minutes": 285,
                        "classes": ["SL", "3A"],
                        "running_days": ["Mon", "Wed", "Thu", "Sat", "Sun"],
                        "runs_on_date": False,
                    },
                ],
            }
        )

    client = make_mock_client(test_settings, handler)
    try:
        result = await run_search_trains_between_stations(
            client,
            test_settings,
            to_station="MDU",
            journey_date="2026-11-30",
            quota="GN",
            match="city",
        )
    finally:
        await client.aclose()

    assert result["status"] == "success"
    assert captured["path"] == "/v1/routes/trains"
    assert captured["params"] == {
        "from": "CBE",
        "to": "MDU",
        "date": "2026-11-30",
        "quota": "GN",
        "match": "city",
    }
    assert result["data"]["timezone"] == "Asia/Kolkata"
    assert result["data"]["count"] == 2
    # Both candidates are preserved (never auto-selected) and running_days/runs_on_date retained
    assert result["data"]["trains"][0]["runs_on_date"] is True
    assert result["data"]["trains"][1]["runs_on_date"] is False
    assert "platform_number" not in result["data"]["trains"][0]


def test_journey_dates_use_asia_kolkata():
    ist_today = current_ist_date("Asia/Kolkata")
    assert len(ist_today) == 10
    assert ist_today[4] == "-" and ist_today[7] == "-"
