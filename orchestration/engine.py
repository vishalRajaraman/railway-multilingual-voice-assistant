"""Main Python Backend Orchestrator coordinating Nemotron, MCP, and SessionStore."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from orchestration.config import OrchestratorSettings
from orchestration.mcp_client import MCPClientError, RailwayMCPClient
from orchestration.nemotron_client import NemotronClient, NemotronClientError
from orchestration.prompts import build_system_prompt
from orchestration.session_store import PassengerSession, SessionStore
from orchestration.validation import (
    resolve_train_selection_from_text,
    summarize_live_status_with_freshness,
    validate_tool_arguments,
)
from railway_mcp.validation import current_ist_date

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrchestratorResponse:
    """Structured response returned by the orchestrator to the API/frontend."""

    session_id: str
    response: str
    language_code: str | None
    requires_clarification: bool
    data: dict[str, Any] | None = None
    tools_used: list[str] | None = None


class RailwayOrchestrator:
    """Central controller for passenger voice/text queries."""

    def __init__(
        self,
        settings: OrchestratorSettings,
        *,
        nemotron: NemotronClient,
        mcp_client: RailwayMCPClient,
        session_store: SessionStore,
    ) -> None:
        self._settings = settings
        self._nemotron = nemotron
        self._mcp = mcp_client
        self._sessions = session_store

    async def handle_message(
        self,
        *,
        session_id: str | None,
        message: str,
        language_code: str | None = None,
    ) -> OrchestratorResponse:
        cleaned_message = (message or "").strip()
        if not cleaned_message:
            return OrchestratorResponse(
                session_id=(session_id or "").strip() or "invalid",
                response="Please say or type your railway question.",
                language_code=language_code,
                requires_clarification=True,
                data={"type": "empty_input"},
                tools_used=[],
            )

        session = self._sessions.get_or_create(session_id)
        if language_code:
            session.language_code = language_code
        active_lang = session.language_code

        # Check if passenger is selecting from candidate trains already in session
        if session.candidate_trains and session.pending_clarification == "select_train":
            picked = resolve_train_selection_from_text(
                cleaned_message, session.candidate_trains
            )
            if picked is not None:
                session.selected_train = picked
                session.pending_clarification = None
                session.conversation_stage = "train_selected"

        session.append_message("user", cleaned_message)

        try:
            discovered_tools = await self._mcp.list_tools()
            openai_tools = [t.to_openai_tool() for t in discovered_tools]
        except MCPClientError as exc:
            logger.warning("orchestrator_mcp_discovery_failed", extra={"code": exc.code})
            openai_tools = []

        today_ist = current_ist_date(self._settings.railway_timezone)
        system_prompt = build_system_prompt(
            origin_station=session.origin_station,
            current_ist_date=today_ist,
            language_code=active_lang,
            selected_train=session.selected_train,
            candidate_trains=session.candidate_trains,
        )

        llm_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *session.messages,
        ]

        tools_used: list[str] = []
        structured_data: dict[str, Any] | None = None
        requires_clarification = False

        try:
            for _ in range(self._settings.max_tool_iterations):
                turn = await self._nemotron.chat_completion(
                    messages=llm_messages,
                    tools=openai_tools or None,
                )

                if not turn.tool_calls:
                    final_text = (
                        turn.content
                        or "I am sorry, I could not process that request. Please try again."
                    )
                    session.append_message("assistant", final_text)
                    session.last_question = final_text if requires_clarification else None
                    return OrchestratorResponse(
                        session_id=session.session_id,
                        response=final_text,
                        language_code=active_lang,
                        requires_clarification=requires_clarification,
                        data=structured_data,
                        tools_used=tools_used,
                    )

                # Append assistant tool-call turn
                llm_messages.append(
                    {
                        "role": "assistant",
                        "content": turn.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in turn.tool_calls
                        ],
                    }
                )

                for tc in turn.tool_calls:
                    tool_payload, clarify, card_data = await self._execute_single_tool(
                        session=session,
                        tool_name=tc.name,
                        raw_args=tc.arguments,
                        today_ist=today_ist,
                    )
                    tools_used.append(tc.name)
                    if clarify:
                        requires_clarification = True
                    if card_data is not None:
                        structured_data = card_data

                    llm_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_payload, ensure_ascii=False),
                        }
                    )

            # Max iterations reached
            fallback_msg = (
                "I found the railway details, but I need a moment to summarize. "
                "Could you please repeat your specific question?"
            )
            session.append_message("assistant", fallback_msg)
            return OrchestratorResponse(
                session_id=session.session_id,
                response=fallback_msg,
                language_code=active_lang,
                requires_clarification=True,
                data=structured_data,
                tools_used=tools_used,
            )

        except NemotronClientError as exc:
            logger.error("orchestrator_nemotron_error", extra={"code": exc.code})
            friendly = (
                "The assistant service is temporarily unavailable. "
                "Please try again in a moment."
            )
            return OrchestratorResponse(
                session_id=session.session_id,
                response=friendly,
                language_code=active_lang,
                requires_clarification=False,
                data={"type": "error", "code": exc.code},
                tools_used=tools_used,
            )

    async def _execute_single_tool(
        self,
        *,
        session: PassengerSession,
        tool_name: str,
        raw_args: dict[str, Any],
        today_ist: str,
    ) -> tuple[dict[str, Any], bool, dict[str, Any] | None]:
        """Validate args, invoke MCP, enforce freshness/ask-dont-pick, and update session."""
        try:
            validated_args = validate_tool_arguments(
                tool_name,
                raw_args,
                default_origin=session.origin_station,
                default_date=today_ist,
            )
        except ValueError as exc:
            return (
                {"status": "error", "error": {"code": "VALIDATION_ERROR", "message": str(exc)}},
                False,
                None,
            )

        try:
            result = await self._mcp.call_tool(tool_name, validated_args)
        except MCPClientError as exc:
            return (
                {"status": "error", "error": {"code": exc.code, "message": exc.message}},
                False,
                None,
            )

        session.last_tool_results[tool_name] = result
        if result.get("status") != "success":
            return (
                {"status": "error", "error": result.get("error")},
                False,
                None,
            )

        data = result.get("data") or {}

        if tool_name == "search_station":
            stations = [
                {k: v for k, v in st.items() if k != "raw"}
                for st in (data.get("stations") or [])
            ]
            ambiguous = bool(data.get("ambiguous"))
            if len(stations) == 1:
                session.destination_station = stations[0].get("station_code")
            elif ambiguous:
                session.pending_clarification = "select_station"
            return (
                {"status": "success", "ambiguous": ambiguous, "stations": stations},
                ambiguous,
                {"type": "station_options", "stations": stations} if ambiguous else None,
            )

        if tool_name == "search_trains_between_stations":
            trains = [
                {k: v for k, v in tr.items() if k != "raw"}
                for tr in (data.get("trains") or [])
            ]
            session.candidate_trains = trains
            if len(trains) > 1:
                session.selected_train = None
                session.pending_clarification = "select_train"
                session.conversation_stage = "awaiting_train_selection"
                return (
                    {
                        "status": "success",
                        "instruction": (
                            "Multiple trains found. Present these options and ask the passenger "
                            "which one they prefer. Do NOT auto-select."
                        ),
                        "trains": trains,
                    },
                    True,
                    {"type": "train_options", "trains": trains},
                )
            if len(trains) == 1:
                session.selected_train = trains[0]
                session.pending_clarification = None
                session.conversation_stage = "train_selected"
            return (
                {"status": "success", "trains": trains},
                False,
                {"type": "train_options", "trains": trains} if trains else None,
            )

        if tool_name == "get_station_board":
            board_trains = [
                {k: v for k, v in tr.items() if k != "raw"}
                for tr in (data.get("trains") or [])
            ][:12]
            return (
                {
                    "status": "success",
                    "station_code": data.get("station_code"),
                    "freshness": data.get("freshness"),
                    "trains": board_trains,
                },
                False,
                {"type": "station_board", "station_code": data.get("station_code"), "trains": board_trains},
            )

        if tool_name == "get_train_live_status":
            summary = summarize_live_status_with_freshness(
                result,
                board_result=session.last_tool_results.get("get_station_board"),
                freshness_threshold_seconds=self._settings.platform_freshness_seconds,
            )
            # If stale, attempt one fresh read (max_age=0) automatically
            if summary.get("platform_classification") == "STALE":
                try:
                    fresh_args = dict(validated_args)
                    fresh_args["max_age"] = 0
                    retried = await self._mcp.call_tool(tool_name, fresh_args)
                    session.last_tool_results[tool_name] = retried
                    summary = summarize_live_status_with_freshness(
                        retried,
                        board_result=session.last_tool_results.get("get_station_board"),
                        freshness_threshold_seconds=self._settings.platform_freshness_seconds,
                    )
                except MCPClientError:
                    pass

            return (
                {"status": "success", "live_status": summary},
                False,
                {"type": "live_status", "live_status": summary},
            )

        return result, False, None
