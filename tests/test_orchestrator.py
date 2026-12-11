"""Unit and integration tests for the Python Backend Orchestrator (Tests 1-9)."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from orchestration.config import OrchestratorSettings
from orchestration.engine import RailwayOrchestrator
from orchestration.mcp_client import DiscoveredTool, MCPClientError
from orchestration.nemotron_client import NemotronClient, NemotronClientError
from orchestration.session_store import SessionStore
from orchestration.validation import (
    filter_trains_by_time_window,
    resolve_station_selection_from_text,
    summarize_live_status_with_freshness,
)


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
    fixed_now = datetime(2026, 11, 29, 14, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    today_ist = "2026-11-29"
    trains = [
        {"train_number": "16618", "train_name": "Rameswaram Express", "departure_time": "15:00"},
        {"train_number": "22668", "train_name": "Nagercoil SF Express", "departure_time": "16:00"},
        {"train_number": "16322", "train_name": "Madurai Express", "departure_time": "17:00"},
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
                                        "arguments": f'{{"from_station": "CBE", "to_station": "MDU", "journey_date": "{today_ist}"}}',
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
        with patch("orchestration.engine.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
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


def test_11_time_window_filter_past_1h_to_future_5h():
    tz = ZoneInfo("Asia/Kolkata")
    now = datetime(2026, 11, 29, 14, 0, tzinfo=tz)
    trains = [
        {"train_number": "10001", "departure_time": "12:30"},  # > 1h past -> excluded
        {"train_number": "10002", "departure_time": "13:30"},  # within past 1h -> window
        {"train_number": "10003", "departure_time": "18:30"},  # within future 5h -> window
        {"train_number": "10004", "departure_time": "20:00"},  # > 5h future -> later
    ]
    buckets = filter_trains_by_time_window(
        trains, now_ist=now, journey_date="2026-11-29", timezone_name="Asia/Kolkata"
    )
    assert [t["train_number"] for t in buckets["past_trains"]] == ["10001"]
    assert [t["train_number"] for t in buckets["window_trains"]] == ["10002", "10003"]
    assert [t["train_number"] for t in buckets["later_trains"]] == ["10004"]


@pytest.mark.asyncio
async def test_12_no_trains_available_fallback():
    mcp = FakeMCPClient(
        {
            "search_trains_between_stations": {
                "status": "success",
                "data": {"trains": []},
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
                                    "id": "call_none",
                                    "type": "function",
                                    "function": {
                                        "name": "search_trains_between_stations",
                                        "arguments": '{"from_station": "CBE", "to_station": "MAS"}',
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
                            "content": "No direct trains are available from Coimbatore to Chennai today. Please check the station enquiry counter.",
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
        res = await orch.handle_message(session_id="s-none", message="Trains to Chennai")
    finally:
        await nemotron.aclose()

    assert res.data is not None and res.data["type"] == "no_trains"
    assert "no direct trains" in res.response.lower()


def test_13_en_route_train_exposes_location_eta_and_expected_platform():
    summary = summarize_live_status_with_freshness(
        {
            "status": "success",
            "data": {
                "train_number": "12678",
                "train_name": "Ernakulam Intercity",
                "status": "RUNNING",
                "status_text": "Running 10 mins late",
                "current_station_code": "PTJ",
                "current_station_name": "Podanur Junction",
                "approaching_station_code": "CBE",
                "approaching_station_name": "Coimbatore Junction",
                "delay_minutes": 10,
                "kiosk_station": {
                    "station_code": "CBE",
                    "station_found": True,
                    "stop": {
                        "eta": "2026-11-29T16:40:00+05:30",
                        "etd": "2026-11-29T16:45:00+05:30",
                        "has_arrived": False,
                        "has_departed": False,
                    },
                    "platform_validation": {
                        "platform_number": "2",
                        "platform_classification": "EXPECTED",
                        "is_within_freshness_target": True,
                        "source_age_seconds": 12.0,
                        "train_stops_at_station": True,
                        "explanation_code": "PLATFORM_EXPECTED_WITHIN_TARGET",
                    },
                },
            },
        }
    )
    assert summary["train_location_state"] == "EN_ROUTE_TO_STATION"
    assert summary["current_station_name"] == "Podanur Junction"
    assert summary["kiosk_eta"] == "2026-11-29T16:40:00+05:30"
    assert summary["platform_number"] == "2"
    assert summary["is_platform_fresh"] is True


@pytest.mark.asyncio
async def test_14_non_english_language_enforced_if_nemotron_slips_into_english():
    mcp = FakeMCPClient()
    # Turn 1: Nemotron slips into English even though passenger asked in Hindi;
    # Turn 2: Rewrite pass translates it into Hindi.
    nemotron = make_nemotron_mock(
        [
            {"choices": [{"message": {"role": "assistant", "content": "How can I help you today?"}}]},
            {"choices": [{"message": {"role": "assistant", "content": "आज मैं आपकी क्या मदद कर सकता हूँ?"}}]},
        ]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        res = await orch.handle_message(
            session_id="s-hi-enforce",
            message="नमस्ते",
            language_code="hi-IN",
        )
    finally:
        await nemotron.aclose()

    assert res.language_code == "hi-IN"
    assert "मदद" in res.spoken_response


def test_15_candidate_stations_followup_resolution():
    candidates = [
        {"station_code": "SBC", "station_name": "KSR BENGALURU"},
        {"station_code": "YPR", "station_name": "YESVANTPUR JN"},
    ]
    assert resolve_station_selection_from_text("the second one", candidates)["station_code"] == "YPR"
    assert resolve_station_selection_from_text("Yesvantpur", candidates)["station_code"] == "YPR"
    assert resolve_station_selection_from_text("SBC", candidates)["station_code"] == "SBC"


@pytest.mark.asyncio
async def test_16_midnight_wraparound_includes_early_morning_next_day_trains():
    fixed_now = datetime(2026, 11, 29, 23, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    def route_handler(args: dict[str, Any]) -> dict[str, Any]:
        if args["journey_date"] == "2026-11-29":
            return {
                "status": "success",
                "data": {"trains": [{"train_number": "11111", "train_name": "Late Night", "departure_time": "23:30"}]},
            }
        return {
            "status": "success",
            "data": {"trains": [{"train_number": "22222", "train_name": "Early Morning", "departure_time": "01:30"}]},
        }

    mcp = FakeMCPClient({"search_trains_between_stations": route_handler})
    nemotron = make_nemotron_mock(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_m",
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
            {"choices": [{"message": {"role": "assistant", "content": "Found two trains."}}]},
        ]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        with patch("orchestration.engine.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
            res = await orch.handle_message(session_id="s-mid", message="Trains to Madurai")
    finally:
        await nemotron.aclose()

    assert res.data is not None
    train_nums = [t["train_number"] for t in res.data["trains"]]
    assert train_nums == ["11111", "22222"]


@pytest.mark.asyncio
async def test_17_specific_station_selection_excludes_other_city_stations():
    store = SessionStore()
    sess = store.get_or_create("s-ypr")
    sess.destination_station = "YPR"
    sess.conversation_stage = "destination_selected"

    captured_args: list[dict[str, Any]] = []

    def route_handler(args: dict[str, Any]) -> dict[str, Any]:
        captured_args.append(args)
        return {
            "status": "success",
            "data": {
                "trains": [
                    {
                        "train_number": "22666",
                        "train_name": "KSR Bengaluru Uday Express",
                        "to_station": "SBC",
                        "departure_time": "05:45",
                    }
                ]
            },
        }

    mcp = FakeMCPClient({"search_trains_between_stations": route_handler})
    nemotron = make_nemotron_mock(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_ypr",
                                    "type": "function",
                                    "function": {
                                        "name": "search_trains_between_stations",
                                        "arguments": '{"from_station": "CBE", "to_station": "YPR", "journey_date": "2026-11-30", "match": "city"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"role": "assistant", "content": "No direct trains to YPR."}}]},
        ]
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=mcp,  # type: ignore[arg-type]
        session_store=store,
    )
    try:
        res = await orch.handle_message(session_id="s-ypr", message="Yesvantpur Junction")
    finally:
        await nemotron.aclose()

    assert captured_args[0]["match"] == "station"
    assert res.requires_clarification is True
    assert res.data is not None and res.data["type"] == "nearby_station_offer"
    assert res.data["nearby_stations"] == ["SBC"]

    # Confirming "yes" reveals the nearby SBC train options
    res2 = await orch.handle_message(session_id="s-ypr", message="Yes")
    assert res2.data is not None and res2.data["type"] == "train_options"
    assert res2.data["trains"][0]["train_number"] == "22666"


@pytest.mark.asyncio
async def test_18_parallel_tool_calls_execute_concurrently():
    import asyncio
    import json
    import time
    from datetime import timezone

    in_flight = 0
    max_in_flight = 0

    class SlowParallelMCP:
        async def list_tools(self):
            return [
                DiscoveredTool(
                    name="get_train_live_status",
                    description="Get train live status",
                    input_schema={"type": "object", "properties": {"train_number": {"type": "string"}}},
                )
            ]

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.08)
            in_flight -= 1
            return {
                "status": "success",
                "data": {
                    "train_number": arguments["train_number"],
                    "train_name": f"Train {arguments['train_number']}",
                    "delay_minutes": 0,
                    "current_station_code": "ED",
                    "current_station_name": "Erode Junction",
                    "kiosk_station": {
                        "station_code": "CBE",
                        "platform_number": "1",
                        "platform_updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                },
            }

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_train_live_status",
                                            "arguments": '{"train_number": "12675"}',
                                        },
                                    },
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "get_train_live_status",
                                            "arguments": '{"train_number": "12679"}',
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Both trains are on time."}}]},
        )

    nemotron = NemotronClient(
        OrchestratorSettings(nvidia_api_key="test-key"),
        transport=httpx.MockTransport(handler),
    )
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=SlowParallelMCP(),  # type: ignore[arg-type]
        session_store=SessionStore(),
    )
    try:
        t0 = time.perf_counter()
        res = await orch.handle_message(
            session_id="s-parallel",
            message="Check status of 12675 and 12679",
        )
        elapsed = time.perf_counter() - t0
    finally:
        await nemotron.aclose()

    assert captured_payloads[0]["parallel_tool_calls"] is True
    assert max_in_flight == 2
    assert elapsed < 0.15
    assert res.tools_used == ["get_train_live_status", "get_train_live_status"]


@pytest.mark.asyncio
async def test_19_local_train_name_falls_back_to_resolver_llm() -> None:
    """When search_train returns 0 matches, resolver_llm resolves local train names via 550B."""
    import json

    search_queries: list[str] = []
    resolver_payloads: list[dict[str, Any]] = []

    class KambanMCP:
        async def list_tools(self) -> list[DiscoveredTool]:
            return [
                DiscoveredTool(
                    name="search_train",
                    description="Search train by name or number",
                    input_schema={
                        "type": "object",
                        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                        "required": ["query"],
                    },
                ),
                DiscoveredTool(
                    name="get_train_live_status",
                    description="Live status",
                    input_schema={
                        "type": "object",
                        "properties": {"train_number": {"type": "string"}},
                        "required": ["train_number"],
                    },
                ),
            ]

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if name == "search_train":
                q = str(arguments.get("query") or "")
                search_queries.append(q)
                if q == "16175":
                    return {
                        "status": "success",
                        "data": {
                            "trains": [
                                {"train_number": "16175", "train_name": "Kamban Express"}
                            ]
                        },
                    }
                return {"status": "success", "data": {"trains": []}}
            if name == "get_train_live_status":
                return {
                    "status": "success",
                    "data": {
                        "train_number": arguments.get("train_number"),
                        "train_name": "Kamban Express",
                        "current_station": "Mayiladuthurai Jn",
                        "delay_minutes": 0,
                        "status": "On Time",
                    },
                }
            raise AssertionError(f"Unexpected tool {name}")

    primary_calls = 0

    def primary_handler(request: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_search_kamban",
                                        "type": "function",
                                        "function": {
                                            "name": "search_train",
                                            "arguments": json.dumps({"query": "Kamban", "limit": 5}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if primary_calls == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_live_16175",
                                        "type": "function",
                                        "function": {
                                            "name": "get_train_live_status",
                                            "arguments": json.dumps({"train_number": "16175"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Kamban Express (16175) is on time."}}]},
        )

    def resolver_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        resolver_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"train_numbers": ["16175"], "official_name": "Kamban Express"}',
                        }
                    }
                ]
            },
        )

    nemotron = NemotronClient(
        OrchestratorSettings(nvidia_api_key="test-key"),
        transport=httpx.MockTransport(primary_handler),
    )
    resolver_llm = NemotronClient(
        OrchestratorSettings(
            nvidia_api_key="test-key",
            nvidia_base_url="https://integrate.api.nvidia.com/v1",
            nvidia_model="nvidia/nemotron-3-ultra-550b-a55b",
        ),
        transport=httpx.MockTransport(resolver_handler),
    )
    store = SessionStore()
    orch = RailwayOrchestrator(
        OrchestratorSettings(),
        nemotron=nemotron,
        mcp_client=KambanMCP(),  # type: ignore[arg-type]
        session_store=store,
        resolver_llm=resolver_llm,
    )
    try:
        res = await orch.handle_message(
            session_id="s-kamban",
            message="Where is Kamban Express?",
        )
    finally:
        await nemotron.aclose()
        await resolver_llm.aclose()

    assert search_queries == ["Kamban", "16175", "Kamban Express"]
    assert len(resolver_payloads) == 1
    assert resolver_payloads[0]["model"] == "nvidia/nemotron-3-ultra-550b-a55b"
    assert resolver_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert res.tools_used == ["search_train", "get_train_live_status"]
    assert "16175" in res.response
