"""Main Python Backend Orchestrator coordinating Nemotron, MCP, and SessionStore."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from orchestration.config import OrchestratorSettings
from orchestration.conversational_response_formatter import (
    detect_indic_language,
    format_conversational_response,
)
from orchestration.mcp_client import MCPClientError, RailwayMCPClient
from orchestration.nemotron_client import NemotronClient, NemotronClientError
from orchestration.prompts import build_system_prompt
from orchestration.session_store import PassengerSession, SessionStore
from orchestration.validation import (
    filter_trains_by_time_window,
    resolve_station_selection_from_text,
    resolve_train_selection_from_text,
    summarize_live_status_with_freshness,
    validate_tool_arguments,
)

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
    display_response: str = ""
    spoken_response: str = ""
    reasoning: str = ""

    def __post_init__(self) -> None:
        if not self.display_response:
            object.__setattr__(self, "display_response", self.response)
        if not self.spoken_response:
            object.__setattr__(self, "spoken_response", self.response)


class RailwayOrchestrator:
    """Central controller for passenger voice/text queries."""

    def __init__(
        self,
        settings: OrchestratorSettings,
        *,
        nemotron: NemotronClient,
        mcp_client: RailwayMCPClient,
        session_store: SessionStore,
        translate_client: Any = None,
        resolver_llm: NemotronClient | None = None,
    ) -> None:
        self._settings = settings
        self._nemotron = nemotron
        self._mcp = mcp_client
        self._sessions = session_store
        self._translate = translate_client
        self._resolver_llm = resolver_llm

    async def _resolve_local_train_name(
        self,
        *,
        query: str,
        session: PassengerSession,
    ) -> list[dict[str, Any]]:
        """Resolve a local/colloquial or misspelled train name via Nemotron 550B and verify on RailCore."""
        cleaned_query = (query or "").strip()
        if not cleaned_query or self._resolver_llm is None:
            return []

        context_lines: list[str] = []
        if session.origin_station:
            if isinstance(session.origin_station, dict):
                context_lines.append(
                    f"Origin station: {session.origin_station.get('station_name') or ''} "
                    f"({session.origin_station.get('station_code') or ''})"
                )
            else:
                context_lines.append(f"Origin station: {session.origin_station}")
        if session.destination_station:
            if isinstance(session.destination_station, dict):
                context_lines.append(
                    f"Destination station: {session.destination_station.get('station_name') or ''} "
                    f"({session.destination_station.get('station_code') or ''})"
                )
            else:
                context_lines.append(f"Destination station: {session.destination_station}")
        if session.selected_train:
            if isinstance(session.selected_train, dict):
                context_lines.append(
                    f"Previously selected train: {session.selected_train.get('train_number') or ''} "
                    f"{session.selected_train.get('train_name') or ''}"
                )
            else:
                context_lines.append(f"Previously selected train: {session.selected_train}")

        recent_msgs = session.messages[-6:] if session.messages else []
        for msg in recent_msgs:
            role = msg.get("role", "user")
            content = str(msg.get("content") or "").strip()
            if content:
                context_lines.append(f"{role}: {content}")

        context_block = "\n".join(context_lines) if context_lines else "None"

        system_prompt = (
            "You are an Indian Railways train-name resolver. "
            "Passengers often use local, colloquial, regional, or speech-to-text misspelled train names "
            "(for example, 'Kamban Express' -> Kamban Express / 16175 or 16176, 'Kovai' -> Kovai Express 12675/12676). "
            "Given the passenger's query and conversation context, identify the official Indian Railways train number(s) "
            "and official train name. "
            'Return ONLY valid JSON with keys: {"train_numbers": ["12345"], "official_name": "..."}. '
            "If unknown, return {\"train_numbers\": [], \"official_name\": \"\"}."
        )
        user_prompt = (
            f"Local/colloquial train query: {cleaned_query}\n"
            f"Conversation context:\n{context_block}"
        )

        try:
            turn = await self._resolver_llm.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools=None,
                temperature=0.0,
                max_tokens=256,
            )
        except Exception as exc:
            logger.warning(
                "local_train_resolver_failed query=%r error=%s",
                cleaned_query,
                exc,
            )
            return []

        raw_text = (turn.content or "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            logger.warning("local_train_resolver_no_json query=%r raw=%r", cleaned_query, raw_text[:200])
            return []

        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            logger.warning("local_train_resolver_bad_json query=%r raw=%r", cleaned_query, raw_text[:200])
            return []

        train_numbers: list[str] = []
        for item in parsed.get("train_numbers") or []:
            digits = re.sub(r"\D", "", str(item))
            if len(digits) == 5 and digits not in train_numbers:
                train_numbers.append(digits)

        official_name = str(parsed.get("official_name") or "").strip()

        candidates: list[str] = list(train_numbers[:3])
        if official_name and official_name.lower() != cleaned_query.lower() and official_name not in candidates:
            candidates.append(official_name)

        if not candidates:
            return []

        logger.info(
            "local_train_resolver_candidates query=%r train_numbers=%s official_name=%r",
            cleaned_query,
            train_numbers,
            official_name,
        )

        results = await asyncio.gather(
            *(self._mcp.call_tool("search_train", {"query": cand, "limit": 5}) for cand in candidates),
            return_exceptions=True,
        )

        verified_trains: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for res in results:
            if isinstance(res, Exception) or not isinstance(res, dict):
                continue
            if res.get("status") != "success":
                continue
            res_data = res.get("data") or {}
            for tr in res_data.get("trains") or []:
                norm = {k: v for k, v in tr.items() if k != "raw"}
                key = str(norm.get("train_number") or norm.get("train_name") or "").strip()
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    verified_trains.append(norm)

        if verified_trains:
            return verified_trains

        if train_numbers:
            return [
                {
                    "train_number": tn,
                    "train_name": official_name or cleaned_query,
                }
                for tn in train_numbers[:3]
            ]

        return []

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
        detected_script = detect_indic_language(cleaned_message)
        if detected_script:
            session.language_code = f"{detected_script}-IN"
        elif language_code:
            # Preserve an established non-English session language when a short follow-up
            # (like a train number) is tagged en-IN by STT
            if (
                not session.language_code
                or session.language_code.startswith("en")
                or not language_code.startswith("en")
            ):
                session.language_code = language_code
        active_lang = session.language_code

        # Check if passenger is selecting from candidate stations or trains already in session
        if session.candidate_stations and session.pending_clarification == "select_station":
            picked_st = resolve_station_selection_from_text(
                cleaned_message, session.candidate_stations
            )
            if picked_st is not None:
                session.destination_station = picked_st.get("station_code")
                session.pending_clarification = None
                session.conversation_stage = "destination_selected"

        if session.candidate_trains:
            picked = resolve_train_selection_from_text(
                cleaned_message, session.candidate_trains
            )
            if picked is not None:
                session.selected_train = picked
                session.pending_clarification = None
                session.conversation_stage = "train_selected"

        if session.nearby_trains and session.pending_clarification == "confirm_nearby_station":
            affirmative = any(
                w in cleaned_message.lower()
                for w in ("yes", "yeah", "ok", "okay", "sure", "ஆம்", "சரி", "ஓகே", "हाँ", "ठीक", "అవును", "ಹೌದು", "അതെ", "হ্যাঁ", "होय", "હા", "ਹਾਂ", "ହଁ")
            )
            if affirmative:
                session.candidate_trains = list(session.nearby_trains)
                session.nearby_trains = []
                session.pending_clarification = "select_train"
                session.conversation_stage = "awaiting_train_selection"
                formatted = format_conversational_response(
                    raw_text="",
                    structured_data={"type": "train_options", "trains": session.candidate_trains},
                    language_code=active_lang,
                    last_opening_phrase=session.last_opening_phrase,
                )
                session.last_opening_phrase = formatted.opening_phrase
                session.append_message("user", cleaned_message)
                session.append_message("assistant", formatted.display_response)
                self._sessions.save()
                return OrchestratorResponse(
                    session_id=session.session_id,
                    response=formatted.display_response,
                    display_response=formatted.display_response,
                    spoken_response=formatted.spoken_response,
                    language_code=active_lang,
                    requires_clarification=True,
                    data={"type": "train_options", "trains": session.candidate_trains},
                    tools_used=[],
                )

        session.append_message("user", cleaned_message)

        try:
            discovered_tools = await self._mcp.list_tools()
            openai_tools = [t.to_openai_tool() for t in discovered_tools]
        except MCPClientError as exc:
            logger.warning("orchestrator_mcp_discovery_failed", extra={"code": exc.code})
            openai_tools = []

        now_ist = datetime.now(ZoneInfo(self._settings.railway_timezone))
        today_ist = now_ist.date().isoformat()
        current_time_ist = now_ist.strftime("%H:%M")
        system_prompt = build_system_prompt(
            origin_station=session.origin_station,
            current_ist_date=today_ist,
            current_ist_time=current_time_ist,
            language_code=active_lang,
            destination_station=session.destination_station,
            selected_train=session.selected_train,
            candidate_trains=session.candidate_trains,
        )

        llm_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *session.messages,
        ]

        tools_used: list[str] = []
        reasoning_steps: list[str] = []
        localize_tasks: list[asyncio.Task[None]] = []
        structured_data: dict[str, Any] | None = None
        requires_clarification = False

        try:
            for _ in range(self._settings.max_tool_iterations):
                turn = await self._nemotron.chat_completion(
                    messages=llm_messages,
                    tools=openai_tools or None,
                )
                if turn.reasoning:
                    reasoning_steps.append(turn.reasoning)

                if not turn.tool_calls:
                    if localize_tasks:
                        await asyncio.gather(*localize_tasks, return_exceptions=True)
                        localize_tasks.clear()
                    if turn.content:
                        raw_final = turn.content
                    elif structured_data is not None:
                        raw_final = ""
                    else:
                        raw_final = "I am sorry, I could not process that request. Please try again."
                    # Guarantee non-English responses never slip into English after tool calls
                    if (
                        raw_final
                        and active_lang
                        and not active_lang.lower().startswith("en")
                        and detect_indic_language(raw_final) is None
                    ):
                        rewrite = await self._nemotron.chat_completion(
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        f"Translate/rewrite the railway enquiry reply naturally into {active_lang}. "
                                        "Keep all train numbers, station names, and times exact. "
                                        "Do NOT use markdown, parentheses station codes, or English sentences."
                                    ),
                                },
                                {"role": "user", "content": raw_final},
                            ],
                            tools=None,
                            temperature=0.1,
                        )
                        if rewrite.content and detect_indic_language(rewrite.content) is not None:
                            raw_final = rewrite.content

                    formatted = format_conversational_response(
                        raw_text=raw_final,
                        structured_data=structured_data,
                        language_code=active_lang,
                        last_opening_phrase=session.last_opening_phrase,
                    )
                    session.last_opening_phrase = formatted.opening_phrase
                    effective_lang = active_lang or (
                        f"{formatted.language}-IN" if formatted.language != "en" else active_lang
                    )
                    if effective_lang:
                        session.language_code = effective_lang
                    session.append_message("assistant", formatted.display_response)
                    session.last_question = (
                        formatted.display_response if requires_clarification else None
                    )
                    self._sessions.save()
                    return OrchestratorResponse(
                        session_id=session.session_id,
                        response=formatted.display_response,
                        display_response=formatted.display_response,
                        spoken_response=formatted.spoken_response,
                        language_code=effective_lang,
                        requires_clarification=requires_clarification,
                        data=structured_data,
                        tools_used=tools_used,
                        reasoning="\n\n".join(reasoning_steps),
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

                tool_results = await asyncio.gather(
                    *(
                        self._execute_single_tool(
                            session=session,
                            tool_name=tc.name,
                            raw_args=tc.arguments,
                            today_ist=today_ist,
                            localize_tasks=localize_tasks,
                        )
                        for tc in turn.tool_calls
                    )
                )

                for tc, (tool_payload, clarify, card_data) in zip(
                    turn.tool_calls, tool_results
                ):
                    tools_used.append(tc.name)
                    if tc.name == "get_train_live_status" and tool_payload.get("status") == "success":
                        requires_clarification = False
                    elif clarify:
                        requires_clarification = True
                    if card_data is not None:
                        if (
                            structured_data is None
                            or structured_data.get("type") != "live_status"
                            or card_data.get("type") == "live_status"
                        ):
                            structured_data = card_data

                    if active_lang and not active_lang.lower().startswith("en"):
                        tool_payload["reply_language"] = active_lang

                    llm_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_payload, ensure_ascii=False),
                        }
                    )

            # Max tool iterations reached: force a final summary without tools
            final_turn = await self._nemotron.chat_completion(
                messages=llm_messages,
                tools=None,
            )
            if localize_tasks:
                await asyncio.gather(*localize_tasks, return_exceptions=True)
                localize_tasks.clear()
            if final_turn.reasoning:
                reasoning_steps.append(final_turn.reasoning)
            raw_final = final_turn.content or (
                ""
                if structured_data is not None
                else "I found the railway details, but I need a moment to summarize. Could you please repeat your specific question?"
            )
            if (
                raw_final
                and active_lang
                and not active_lang.lower().startswith("en")
                and detect_indic_language(raw_final) is None
            ):
                rewrite = await self._nemotron.chat_completion(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"Translate/rewrite the railway enquiry reply naturally into {active_lang}. "
                                "Keep all train numbers, station names, and times exact. "
                                "Do NOT use markdown, parentheses station codes, or English sentences."
                            ),
                        },
                        {"role": "user", "content": raw_final},
                    ],
                    tools=None,
                    temperature=0.1,
                )
                if rewrite.content and detect_indic_language(rewrite.content) is not None:
                    raw_final = rewrite.content

            formatted = format_conversational_response(
                raw_text=raw_final,
                structured_data=structured_data,
                language_code=active_lang,
                last_opening_phrase=session.last_opening_phrase,
            )
            session.last_opening_phrase = formatted.opening_phrase
            session.append_message("assistant", formatted.display_response)
            self._sessions.save()
            return OrchestratorResponse(
                session_id=session.session_id,
                response=formatted.display_response,
                display_response=formatted.display_response,
                spoken_response=formatted.spoken_response,
                language_code=active_lang,
                requires_clarification=requires_clarification,
                data=structured_data,
                tools_used=tools_used,
                reasoning="\n\n".join(reasoning_steps),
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

    async def _localize_card_in_background(
        self,
        *,
        card_data: dict[str, Any] | None,
        language_code: str,
        session: PassengerSession,
        target_key: str,
        kind: str,
    ) -> None:
        """Populate localized_* fields on card_data concurrently while main LLM runs."""
        if self._translate is None or not card_data:
            return
        if kind == "stations":
            items = card_data.get(target_key) or []
            if items:
                localized = await self._translate.localize_stations(
                    items, target_language_code=language_code
                )
                card_data[target_key] = localized
                session.candidate_stations = localized
        elif kind == "trains":
            items = card_data.get(target_key) or []
            if items:
                localized = await self._translate.localize_trains(
                    items, target_language_code=language_code
                )
                card_data[target_key] = localized
                if card_data.get("type") == "train_options":
                    session.candidate_trains = localized
        elif kind == "live_status":
            summary = card_data.get(target_key)
            if isinstance(summary, dict) and summary.get("ok"):
                t_name = str(summary.get("train_name") or "").strip()
                c_name = str(summary.get("current_station_name") or "").strip()
                t_coro = (
                    self._translate.translate_station_name(
                        t_name, target_language_code=language_code
                    )
                    if t_name
                    else None
                )
                c_coro = (
                    self._translate.translate_station_name(
                        c_name, target_language_code=language_code
                    )
                    if c_name
                    else None
                )
                if t_coro and c_coro:
                    loc_t, loc_c = await asyncio.gather(t_coro, c_coro)
                    summary["localized_train_name"] = loc_t
                    summary["localized_current_station_name"] = loc_c
                elif t_coro:
                    summary["localized_train_name"] = await t_coro
                elif c_coro:
                    summary["localized_current_station_name"] = await c_coro
                if session.selected_train and summary.get("localized_train_name"):
                    session.selected_train["train_name"] = summary["localized_train_name"]

    async def _execute_single_tool(
        self,
        *,
        session: PassengerSession,
        tool_name: str,
        raw_args: dict[str, Any],
        today_ist: str,
        localize_tasks: list[asyncio.Task[None]] | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, Any] | None]:
        """Validate args, invoke MCP, enforce freshness/ask-dont-pick, and update session."""
        try:
            validated_args = validate_tool_arguments(
                tool_name,
                raw_args,
                default_origin=session.origin_station,
                default_date=today_ist,
            )
            # Guard against accidentally reversing origin/destination when destination is known
            if (
                tool_name == "search_trains_between_stations"
                and session.destination_station
                and validated_args.get("to_station") == session.origin_station
                and validated_args.get("from_station") == session.destination_station
            ):
                validated_args["from_station"] = session.origin_station
                validated_args["to_station"] = session.destination_station

            # If the passenger chose a specific station (e.g. YPR), use exact station match
            # instead of city-wide match so trains to other stations (e.g. SBC) aren't mixed in.
            if (
                tool_name == "search_trains_between_stations"
                and session.destination_station
                and validated_args.get("to_station") == session.destination_station
                and session.conversation_stage == "destination_selected"
            ):
                validated_args["match"] = "station"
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
            card_data = {"type": "station_options", "stations": stations} if ambiguous else None
            if (
                self._translate is not None
                and session.language_code
                and not session.language_code.lower().startswith("en")
                and stations
            ):
                if localize_tasks is not None and card_data is not None:
                    localize_tasks.append(
                        asyncio.create_task(
                            self._localize_card_in_background(
                                card_data=card_data,
                                language_code=session.language_code,
                                session=session,
                                target_key="stations",
                                kind="stations",
                            )
                        )
                    )
                elif localize_tasks is None:
                    stations = await self._translate.localize_stations(
                        stations, target_language_code=session.language_code
                    )
                    if card_data is not None:
                        card_data["stations"] = stations
            session.candidate_stations = stations
            if len(stations) == 1:
                session.destination_station = stations[0].get("station_code")
                session.pending_clarification = None
            elif ambiguous:
                session.pending_clarification = "select_station"
            return (
                {
                    "status": "success",
                    "ambiguous": ambiguous,
                    "stations": stations,
                    "instruction": (
                        "ONLY ask the passenger which station they want if they did NOT name a specific train. "
                        "If they already named a specific train (e.g. Vande Bharat, Kovai, Cheran, Shatabdi), "
                        "do NOT ask about stations — call search_train with that train name immediately."
                    ),
                },
                ambiguous,
                card_data,
            )

        if tool_name == "search_train":
            trains = [
                {k: v for k, v in tr.items() if k != "raw"}
                for tr in (data.get("trains") or [])
            ]
            if not trains and self._resolver_llm is not None:
                trains = await self._resolve_local_train_name(
                    query=str(validated_args.get("query") or ""),
                    session=session,
                )
            if (
                self._translate is not None
                and session.language_code
                and not session.language_code.lower().startswith("en")
                and trains
                and localize_tasks is None
            ):
                trains = await self._translate.localize_trains(
                    trains, target_language_code=session.language_code
                )
            if len(trains) == 1:
                session.selected_train = trains[0]
                session.pending_clarification = None
                session.conversation_stage = "train_selected"
                instruction = (
                    "Found the matching train. If the passenger asked for its live status, "
                    "location, delay, or platform, immediately call get_train_live_status "
                    "with its train_number."
                )
                return (
                    {
                        "status": "success",
                        "ambiguous": False,
                        "trains": trains,
                        "instruction": instruction,
                    },
                    False,
                    None,
                )
            if len(trains) > 1:
                session.candidate_trains = trains
                instruction = (
                    "Multiple matching trains found (often outbound from CBE vs inbound to CBE). "
                    "If the passenger's query makes the direction clear (e.g. leaving from CBE vs "
                    "arriving at CBE, or toward a specific destination), pick the matching train_number "
                    "and immediately call get_train_live_status. Otherwise, ask which train/direction they mean."
                )
                return (
                    {
                        "status": "success",
                        "ambiguous": True,
                        "trains": trains,
                        "instruction": instruction,
                    },
                    False,
                    {"type": "train_options", "trains": trains},
                )
            return (
                {"status": "success", "ambiguous": False, "trains": []},
                False,
                None,
            )

        if tool_name == "search_trains_between_stations":
            requested_to = str(validated_args.get("to_station") or "").upper()
            raw_trains = [
                {k: v for k, v in tr.items() if k != "raw"}
                for tr in (data.get("trains") or [])
            ]
            # If exact station mode is active, keep only trains actually going to requested_to,
            # and save any other city-station trains as nearby_trains for confirmation.
            nearby_raw_trains: list[dict[str, Any]] = []
            if validated_args.get("match") == "station" and requested_to:
                all_trains = [
                    t
                    for t in raw_trains
                    if not t.get("to_station")
                    or str(t.get("to_station")).strip().upper() == requested_to
                ]
                nearby_raw_trains = [
                    t
                    for t in raw_trains
                    if t.get("to_station")
                    and str(t.get("to_station")).strip().upper() != requested_to
                ]
            else:
                all_trains = raw_trains
            requested_date = validated_args.get("journey_date") or today_ist
            now_ist = datetime.now(ZoneInfo(self._settings.railway_timezone))

            if requested_date == today_ist:
                # If now + 5h crosses midnight, also fetch tomorrow's trains so 00:00-04:59 departures are included
                window_end = now_ist + timedelta(hours=5.0)
                if window_end.date() > now_ist.date():
                    tomorrow_ist = window_end.date().isoformat()
                    try:
                        tmr_args = dict(validated_args)
                        tmr_args["journey_date"] = tomorrow_ist
                        tmr_res = await self._mcp.call_tool(tool_name, tmr_args)
                        if tmr_res.get("status") == "success":
                            seen_keys = {
                                (t.get("train_number"), t.get("departure_time"))
                                for t in all_trains
                            }
                            for tr in (tmr_res.get("data") or {}).get("trains") or []:
                                clean_tr = {k: v for k, v in tr.items() if k != "raw"}
                                clean_tr["_query_date"] = tomorrow_ist
                                key = (clean_tr.get("train_number"), clean_tr.get("departure_time"))
                                if key not in seen_keys:
                                    all_trains.append(clean_tr)
                                    seen_keys.add(key)
                    except MCPClientError:
                        pass

                buckets = filter_trains_by_time_window(
                    all_trains,
                    now_ist=now_ist,
                    journey_date=requested_date,
                    timezone_name=self._settings.railway_timezone,
                    past_hours=1.0,
                    future_hours=5.0,
                )
                trains = [
                    {k: v for k, v in tr.items() if k != "_query_date"}
                    for tr in buckets["window_trains"]
                ]
                later_trains = [
                    {k: v for k, v in tr.items() if k != "_query_date"}
                    for tr in buckets["later_trains"]
                ]
                past_trains = [
                    {k: v for k, v in tr.items() if k != "_query_date"}
                    for tr in buckets["past_trains"]
                ]
            else:
                trains = []
                later_trains = all_trains
                past_trains = []

            if (
                self._translate is not None
                and session.language_code
                and not session.language_code.lower().startswith("en")
                and localize_tasks is None
            ):
                if trains:
                    trains = await self._translate.localize_trains(
                        trains, target_language_code=session.language_code
                    )
                if later_trains:
                    later_trains = await self._translate.localize_trains(
                        later_trains, target_language_code=session.language_code
                    )
                if past_trains:
                    past_trains = await self._translate.localize_trains(
                        past_trains, target_language_code=session.language_code
                    )

            def _maybe_bg_trains(card: dict[str, Any] | None) -> dict[str, Any] | None:
                if (
                    card is not None
                    and localize_tasks is not None
                    and self._translate is not None
                    and session.language_code
                    and not session.language_code.lower().startswith("en")
                    and card.get("trains")
                ):
                    localize_tasks.append(
                        asyncio.create_task(
                            self._localize_card_in_background(
                                card_data=card,
                                language_code=session.language_code,
                                session=session,
                                target_key="trains",
                                kind="trains",
                            )
                        )
                    )
                return card

            session.candidate_trains = trains

            if not trains and later_trains:
                payload_later: dict[str, Any] = {
                    "status": "success",
                    "no_trains_in_window": True,
                    "instruction": (
                        "No trains are operating in the [past 1 hr, next 5 hrs] window. "
                        "If the passenger asked about a specific train that already departed, check "
                        "'departed_earlier_today' and immediately call get_train_live_status for it. "
                        "Otherwise, share the later scheduled train timings below and advise the passenger "
                        "to check back within the last 1 hour before departure for live platform details."
                    ),
                    "later_trains": later_trains,
                }
                if past_trains:
                    payload_later["departed_earlier_today"] = past_trains
                return (
                    payload_later,
                    False,
                    _maybe_bg_trains({"type": "later_trains", "trains": later_trains}),
                )

            if not trains and not later_trains and past_trains:
                return (
                    {
                        "status": "success",
                        "no_upcoming_trains": True,
                        "instruction": (
                            "All matching trains for today have already departed earlier. "
                            "If the passenger asked about a specific train or its current/live location, "
                            "match it from 'departed_earlier_today' and immediately call get_train_live_status. "
                            "Otherwise, inform the passenger that today's trains on this route have already departed."
                        ),
                        "departed_earlier_today": past_trains,
                    },
                    False,
                    _maybe_bg_trains({"type": "train_options", "trains": past_trains}),
                )

            if not trains and not later_trains:
                # Check if city-wide fallback trains exist at nearby stations
                if validated_args.get("match") == "station" and requested_to and not nearby_raw_trains:
                    try:
                        city_args = dict(validated_args)
                        city_args["match"] = "city"
                        city_res = await self._mcp.call_tool(tool_name, city_args)
                        if city_res.get("status") == "success":
                            nearby_raw_trains = [
                                {k: v for k, v in tr.items() if k != "raw"}
                                for tr in ((city_res.get("data") or {}).get("trains") or [])
                                if str(tr.get("to_station") or "").strip().upper() != requested_to
                            ]
                    except MCPClientError:
                        pass

                if nearby_raw_trains:
                    if (
                        self._translate is not None
                        and session.language_code
                        and not session.language_code.lower().startswith("en")
                    ):
                        nearby_raw_trains = await self._translate.localize_trains(
                            nearby_raw_trains, target_language_code=session.language_code
                        )
                    session.nearby_trains = nearby_raw_trains
                    session.pending_clarification = "confirm_nearby_station"
                    session.conversation_stage = "awaiting_nearby_confirmation"
                    alt_stations = sorted(
                        {
                            str(t.get("to_station") or "").strip().upper()
                            for t in nearby_raw_trains
                            if t.get("to_station")
                        }
                    )
                    return (
                        {
                            "status": "success",
                            "no_direct_trains_for_requested_station": True,
                            "requested_station": requested_to,
                            "nearby_station_codes": alt_stations,
                            "instruction": (
                                f"Tell the passenger clearly that there are NO trains to {requested_to}, "
                                f"but there are trains to nearby station(s) {', '.join(alt_stations)}. "
                                "Ask if they would like to check those nearby-station trains instead. "
                                "Do NOT check live status or list full schedules until they confirm."
                            ),
                        },
                        True,
                        {
                            "type": "nearby_station_offer",
                            "requested_station": requested_to,
                            "nearby_stations": alt_stations,
                        },
                    )

                return (
                    {
                        "status": "success",
                        "no_trains_available": True,
                        "instruction": (
                            "Zero direct trains were found for this route and date. "
                            "Politely inform the passenger and suggest checking the station enquiry counter "
                            "or trying another destination or date."
                        ),
                        "trains": [],
                    },
                    False,
                    {"type": "no_trains", "trains": []},
                )

            if len(trains) > 1:
                session.selected_train = None
                session.pending_clarification = "select_train"
                session.conversation_stage = "awaiting_train_selection"
                multi_payload: dict[str, Any] = {
                    "status": "success",
                    "instruction": (
                        "Multiple trains found in the [past 1 hr, next 5 hrs] window. "
                        "If the passenger named a specific train (including one that already left/departed earlier, "
                        "or with minor speech-to-text spelling differences), find it in 'trains' or "
                        "'departed_earlier_today' and immediately call get_train_live_status for that train. "
                        "Otherwise, list 'trains' and ask the passenger which train they want. "
                        "Do NOT auto-select or give a platform before they choose."
                    ),
                    "trains": trains,
                }
                if past_trains:
                    multi_payload["departed_earlier_today"] = past_trains
                return (
                    multi_payload,
                    True,
                    _maybe_bg_trains({"type": "train_options", "trains": trains}),
                )
            if len(trains) == 1:
                session.selected_train = trains[0]
                session.pending_clarification = None
                session.conversation_stage = "train_selected"
            single_payload: dict[str, Any] = {"status": "success", "trains": trains}
            if past_trains:
                single_payload["departed_earlier_today"] = past_trains
            return (
                single_payload,
                False,
                _maybe_bg_trains({"type": "train_options", "trains": trains}) if trains else None,
            )

        if tool_name == "get_station_board":
            board_trains = [
                {k: v for k, v in tr.items() if k != "raw"}
                for tr in (data.get("trains") or [])
            ][:12]
            card_data = {"type": "station_board", "station_code": data.get("station_code"), "trains": board_trains}
            if (
                self._translate is not None
                and session.language_code
                and not session.language_code.lower().startswith("en")
                and board_trains
            ):
                if localize_tasks is not None:
                    localize_tasks.append(
                        asyncio.create_task(
                            self._localize_card_in_background(
                                card_data=card_data,
                                language_code=session.language_code,
                                session=session,
                                target_key="trains",
                                kind="trains",
                            )
                        )
                    )
                else:
                    board_trains = await self._translate.localize_trains(
                        board_trains, target_language_code=session.language_code
                    )
                    card_data["trains"] = board_trains
            return (
                {
                    "status": "success",
                    "station_code": data.get("station_code"),
                    "freshness": data.get("freshness"),
                    "trains": board_trains,
                },
                False,
                card_data,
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

            card_data = {"type": "live_status", "live_status": summary}
            if (
                self._translate is not None
                and session.language_code
                and not session.language_code.lower().startswith("en")
                and summary.get("ok")
            ):
                if localize_tasks is not None:
                    localize_tasks.append(
                        asyncio.create_task(
                            self._localize_card_in_background(
                                card_data=card_data,
                                language_code=session.language_code,
                                session=session,
                                target_key="live_status",
                                kind="live_status",
                            )
                        )
                    )
                else:
                    if summary.get("train_name"):
                        summary["localized_train_name"] = await self._translate.translate_station_name(
                            str(summary["train_name"]), target_language_code=session.language_code
                        )
                    if summary.get("current_station_name"):
                        summary["localized_current_station_name"] = (
                            await self._translate.translate_station_name(
                                str(summary["current_station_name"]),
                                target_language_code=session.language_code,
                            )
                        )

            if summary.get("ok"):
                session.selected_train = {
                    "train_number": summary.get("train_number"),
                    "train_name": summary.get("localized_train_name") or summary.get("train_name"),
                }

            return (
                {"status": "success", "live_status": summary},
                False,
                card_data,
            )

        return result, False, None
