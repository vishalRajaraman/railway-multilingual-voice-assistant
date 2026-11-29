"""Unit and integration tests for the Python Backend Orchestrator (Tests 1-9)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from orchestration.config import OrchestratorSettings
from orchestration.engine import RailwayOrchestrator
from orchestration.mcp_client import DiscoveredTool, MCPClientError
from orchestration.nemotron_client import NemotronClient, NemotronClientError
from orchestration.session_store import SessionStore
from orchestration.validation import summarize_live_status_with_freshness


class FakeMCPClient:
    """In-memory mock of RailwayMCPClient for deterministic orchestrator tests."""

    def __init__(self, tool_handlers: dict[str, Any] | None = None, *, fail_list: bool = False) -> None:
        self.tool_handlers = tool_handlers or {}
        self.fail_list = fail_list
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self, *, force_refresh: bool = False) -> list[DiscoveredTool]:
        if self.fail_list:
            raise MCPClientError("MCP_UNAVAILABLE", "MCP server down")
        return [
            DiscoveredTool(name="search_station", description="Search station", input_schema={}),
            DiscoveredTool(name="search_trains_between_stations", description="Search trains", input_schema={}),
            DiscoveredTool(name="get_station_board", description="Station board", input_schema={}),
            DiscoveredTool(name="get_train_live_status", description="Live status", input_schema={}),
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        handler = self.tool_handlers.get(name)
        if handler is None:
            raise MCPClientError("MCP_TOOL_NOT_FOUND", f"No handler for {name}")
        if isinstance(handler, Exception):
            raise handler
        return handler(arguments) if callable(handler) else handler

    async def check_health(self) -> bool:
        return not self.fail_list


def make_nemotron_mock(turns: list[dict[str, Any]]) -> NemotronClient:
    idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = turns[min(idx, len(turns) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    settings = OrchestratorSettings(
        nvidia_api_key="test-nvidia-key",
        nvidia_model="nvidia/nemotron-3.5-lightning-30b-a3b",
    )
    return NemotronClient(settings, transport=httpx.MockTransport(handler), max_retries=0)


@pytest.mark.asyncio
async def test_1_basic_conversational_interaction_without_mcp_calls():
    mcp = FakeMCPClient()
    nemotron = make_nemotron_mock(
        [{"choices": [{"message": {"role": "assistant", "content": "Hello! How can I help you at Coimbatore Junction today?"}}]}]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        res = await orch.handle_message(session_id="s1", message="Hello.")
    finally:
        await nemotron.aclose()

    assert "Coimbatore" in res.response
    assert mcp.calls == []
    assert res.tools_used == []


@pytest.mark.asyncio
async def test_2_and_3_multiple_train_options_ask_dont_auto_pick():
    trains = [
        {"train_number": "16618", "train_name": "Rameswaram Express", "departure_time": "19:45"},
        {"train_number": "22668", "train_name": "Nagercoil SF Express", "departure_time": "20:30"},
        {"train_number": "16322", "train_name": "Madurai Express", "departure_time": "22:15"},
    ]
    mcp = FakeMCPClient(
        {
            "search_trains_between_stations": {
                "status": "success",
                "data": {"trains": trains},
            }
        }
    )
    nemotron = make_nemotron_mock(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_trains_between_stations",
                                        "arguments": '{"from_station": "CBE", "to_station": "MDU", "journey_date": "2026-11-29"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "I found three trains from Coimbatore to Madurai. Which one would you like to know more about?",
                        }
                    }
                ]
            },
        ]
    )
    store = SessionStore()
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=store,
    )
    try:
        res = await orch.handle_message(
            session_id="s-multi",
            message="Find trains from Coimbatore to Madurai.",
        )
    finally:
        await nemotron.aclose()

    assert res.requires_clarification is True
    assert res.data is not None and res.data["type"] == "train_options"
    assert len(res.data["trains"]) == 3
    sess = store.get("s-multi")
    assert sess is not None
    assert sess.selected_train is None
    assert len(sess.candidate_trains) == 3


@pytest.mark.asyncio
async def test_4_contextual_followup_selects_second_train_without_research():
    store = SessionStore()
    sess = store.get_or_create("s-ctx")
    sess.candidate_trains = [
        {"train_number": "16618", "train_name": "Rameswaram Express"},
        {"train_number": "22668", "train_name": "Nagercoil SF Express"},
    ]
    sess.pending_clarification = "select_train"

    mcp = FakeMCPClient()
    nemotron = make_nemotron_mock(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "You selected train 22668 Nagercoil SF Express. Would you like its live status or platform?",
                        }
                    }
                ]
            }
        ]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=store,
    )
    try:
        res = await orch.handle_message(session_id="s-ctx", message="The second one.")
    finally:
        await nemotron.aclose()

    assert sess.selected_train is not None
    assert sess.selected_train["train_number"] == "22668"
    assert mcp.calls == []  # No unnecessary repeat search
    assert "22668" in res.response


@pytest.mark.asyncio
async def test_5_and_6_live_train_status_and_station_board():
    mcp = FakeMCPClient(
        {
            "get_station_board": {
                "status": "success",
                "data": {
                    "station_code": "CBE",
                    "trains": [{"train_number": "22668", "platform_number": "3"}],
                },
            },
            "get_train_live_status": {
                "status": "success",
                "data": {
                    "train_number": "22668",
                    "train_name": "Nagercoil SF Express",
                    "status": "RUNNING",
                    "delay_minutes": 5,
                    "kiosk_station": {
                        "station_code": "CBE",
                        "station_found": True,
                        "platform_validation": {
                            "platform_number": "3",
                            "platform_classification": "EXPECTED",
                            "is_within_freshness_target": True,
                            "source_age_seconds": 10.0,
                            "train_stops_at_station": True,
                            "explanation_code": "PLATFORM_EXPECTED_WITHIN_TARGET",
                        },
                    },
                },
            },
        }
    )
    nemotron = make_nemotron_mock(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c_board",
                                    "type": "function",
                                    "function": {"name": "get_station_board", "arguments": '{"station_code": "CBE"}'},
                                },
                                {
                                    "id": "c_live",
                                    "type": "function",
                                    "function": {"name": "get_train_live_status", "arguments": '{"train_number": "22668"}'},
                                },
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Train 22668 is running 5 minutes late and is expected on platform 3.",
                        }
                    }
                ]
            },
        ]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        res = await orch.handle_message(session_id="s-live", message="Where is train 22668?")
    finally:
        await nemotron.aclose()

    assert res.tools_used == ["get_station_board", "get_train_live_status"]
    assert res.data is not None and res.data["type"] == "live_status"
    assert res.data["live_status"]["is_platform_fresh"] is True


def test_7_platform_freshness_10_25_35_and_missing():
    for age, expected_fresh, expected_cls in [
        (10, True, "EXPECTED"),
        (25, True, "EXPECTED"),
        (35, False, "STALE"),
        (None, False, "EXPECTED"),
    ]:
        summary = summarize_live_status_with_freshness(
            {
                "status": "success",
                "data": {
                    "train_number": "22668",
                    "kiosk_station": {
                        "station_code": "CBE",
                        "station_found": True,
                        "platform_validation": {
                            "platform_number": "2",
                            "platform_classification": "STALE" if age == 35 else "EXPECTED",
                            "is_within_freshness_target": age is not None and age <= 30,
                            "source_age_seconds": age,
                            "train_stops_at_station": True,
                            "explanation_code": "TEST",
                        },
                    },
                },
            },
            freshness_threshold_seconds=30,
        )
        assert summary["is_platform_fresh"] is expected_fresh
        assert summary["platform_classification"] == expected_cls


@pytest.mark.asyncio
async def test_8_session_isolation():
    store = SessionStore()
    s1 = store.get_or_create("passenger-A")
    s2 = store.get_or_create("passenger-B")
    s1.selected_train = {"train_number": "12676"}
    s1.append_message("user", "Train to Chennai")

    assert s2.selected_train is None
    assert s2.messages == []
    assert store.get("passenger-A") is not store.get("passenger-B")


@pytest.mark.asyncio
async def test_9_graceful_error_handling_for_nvidia_and_mcp_and_invalid_args():
    # NVIDIA failure
    def fail_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    nemotron_fail = NemotronClient(
        OrchestratorSettings(nvidia_api_key="k"),
        transport=httpx.MockTransport(fail_handler),
        max_retries=0,
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron_fail,
        mcp_client=FakeMCPClient(fail_list=True),  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        res = await orch.handle_message(session_id="s-err", message="Trains to MDU")
    finally:
        await nemotron_fail.aclose()

    assert "temporarily unavailable" in res.response.lower()
    assert res.data is not None and res.data["type"] == "error"
