"""Tests for MCP server registration, envelope, auth, and existing app integrity."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from railway_mcp.config import Settings
from railway_mcp.server import create_mcp_server
from tests.conftest import json_response, make_mock_client


@pytest.mark.asyncio
async def test_mcp_server_registers_all_four_tools_and_standard_envelope(test_settings):
    def handler(_request: httpx.Request) -> httpx.Response:
        return json_response({"stations": [{"station_code": "MDU", "station_name": "Madurai"}]})

    client = make_mock_client(test_settings, handler)
    mcp = create_mcp_server(test_settings, client=client)
    try:
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "search_station",
            "search_train",
            "search_trains_between_stations",
            "get_station_board",
            "get_train_live_status",
        }

        _content, structured = await mcp.call_tool("search_station", {"query": "Madurai", "limit": 5})
        assert set(structured.keys()) >= {"tool", "status", "data", "metadata", "error"}
        assert structured["tool"] == "search_station"
        assert structured["status"] == "success"
        assert structured["error"] is None
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_mcp_server_starts_without_passenger_session_and_enforces_bearer_auth():
    settings = Settings(
        railcore_key=None,
        mcp_host="127.0.0.1",
        mcp_port=8001,
        mcp_auth_token="secret-service-token",
    )
    mcp = create_mcp_server(settings)
    app = mcp.streamable_http_app()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["service"] == "railway-mcp"
        assert body["mcp_auth_enabled"] is True

        # Unauthenticated MCP request must be rejected
        unauth = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert unauth.status_code == 401


def test_existing_frontend_and_speech_app_remain_intact():
    repo_root = Path(__file__).resolve().parent.parent
    assert (repo_root / "static" / "index.html").is_file()
    assert (repo_root / "static" / "app.js").is_file()
    assert (repo_root / "static" / "styles.css").is_file()

    import speech_to_text

    routes = {route.path for route in speech_to_text.app.routes}
    assert "/" in routes
    assert "/api/transcribe" in routes


@pytest.mark.asyncio
async def test_search_station_filters_unrelated_phonetic_matches_but_keeps_same_city(test_settings):
    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("q", "")
        if q.lower() == "dehradun":
            return json_response(
                {
                    "results": [
                        {"station_code": "DDN", "station_name": "DEHRA DUN", "city": "Uttarakhand"},
                        {"station_code": "DOS", "station_name": "DEHRI ON SON", "city": "Dehri"},
                        {"station_code": "DEHR", "station_name": "DEHU ROAD", "city": "Pune"},
                    ]
                }
            )
        return json_response(
            {
                "results": [
                    {"station_code": "MAS", "station_name": "MGR CHENNAI CTL", "city": "Chennai"},
                    {"station_code": "MS", "station_name": "CHENNAI EGMORE", "city": "Chennai"},
                    {"station_code": "TBM", "station_name": "TAMBARAM", "city": "Chennai"},
                    {"station_code": "CHNN", "station_name": "CHANNAPATNA", "city": "Ramanagara"},
                ]
            }
        )

    client = make_mock_client(test_settings, handler)
    mcp = create_mcp_server(test_settings, client=client)
    try:
        _c1, dehradun_res = await mcp.call_tool("search_station", {"query": "Dehradun", "limit": 5})
        assert dehradun_res["data"]["ambiguous"] is False
        assert [s["station_code"] for s in dehradun_res["data"]["stations"]] == ["DDN"]

        _c2, chennai_res = await mcp.call_tool("search_station", {"query": "Chennai", "limit": 5})
        assert chennai_res["data"]["ambiguous"] is True
        assert [s["station_code"] for s in chennai_res["data"]["stations"]] == ["MAS", "MS", "TBM"]
    finally:
        await client.aclose()
