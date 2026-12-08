"""Orchestrator-side validation, contextual selection, and 30s freshness enforcement."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from railway_mcp.schemas.inputs import (
    GetStationBoardInput,
    GetTrainLiveStatusInput,
    SearchStationInput,
    SearchTrainInput,
    SearchTrainsBetweenStationsInput,
)
from railway_mcp.schemas.outputs import PlatformValidationResult
from railway_mcp.validation import reconcile_board_and_status

_ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(first|1st|option\s*1)\b", re.IGNORECASE), 0),
    (re.compile(r"\b(second|2nd|option\s*2)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(third|3rd|option\s*3)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(fourth|4th|option\s*4)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(fifth|5th|option\s*5)\b", re.IGNORECASE), 4),
)
_TRAIN_NO_RE = re.compile(r"\b(\d{5})\b")


def _is_blank_or_null(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in {"", "none", "null"}


def validate_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    default_origin: str = "CBE",
    default_date: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize Nemotron-proposed MCP tool arguments."""
    args = dict(arguments or {})
    try:
        if tool_name == "search_station":
            parsed = SearchStationInput(**args)
            return parsed.model_dump()

        if tool_name == "search_train":
            parsed = SearchTrainInput(**args)
            return parsed.model_dump()

        if tool_name == "search_trains_between_stations":
            if _is_blank_or_null(args.get("from_station")):
                args["from_station"] = default_origin
            if _is_blank_or_null(args.get("journey_date")) and default_date:
                args["journey_date"] = default_date
            parsed = SearchTrainsBetweenStationsInput(**args)
            return parsed.model_dump()

        if tool_name == "get_station_board":
            if _is_blank_or_null(args.get("station_code")):
                args["station_code"] = default_origin
            parsed = GetStationBoardInput(**args)
            return parsed.model_dump()

        if tool_name == "get_train_live_status":
            if _is_blank_or_null(args.get("journey_date")) or (
                default_date and str(args.get("journey_date")).strip() == default_date
            ):
                args["journey_date"] = None
            parsed = GetTrainLiveStatusInput(**args)
            return parsed.model_dump(exclude_none=True)

    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0]["msg"])) from exc

    raise ValueError(f"Unsupported tool: {tool_name}")


def resolve_train_selection_from_text(
    user_text: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Resolve an ordinal ('the second one') or train number ('22668') from session candidates."""
    if not candidates or not user_text:
        return None

    # 1. Explicit 5-digit train number match
    num_match = _TRAIN_NO_RE.search(user_text)
    if num_match:
        target = num_match.group(1)
        for train in candidates:
            if str(train.get("train_number") or "").strip() == target:
                return train

    # 2. Ordinal match ("first", "second", "2nd", etc.)
    for pattern, idx in _ORDINAL_PATTERNS:
        if pattern.search(user_text) and 0 <= idx < len(candidates):
            return candidates[idx]

    # 3. Train name substring match
    lowered = user_text.strip().lower()
    if len(lowered) >= 4:
        matches = [
            t
            for t in candidates
            if str(t.get("train_name") or "").strip().lower()
            and str(t.get("train_name") or "").strip().lower() in lowered
        ]
        if len(matches) == 1:
            return matches[0]

    return None


def resolve_station_selection_from_text(
    user_text: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Resolve an ordinal ('the second one'), station code ('YPR'), or name from candidates."""
    if not candidates or not user_text:
        return None

    lowered = user_text.strip().lower()

    # 1. Exact station code token match
    tokens = set(re.findall(r"\b[A-Z0-9]{2,6}\b", user_text.upper()))
    for st in candidates:
        code = str(st.get("station_code") or "").strip().upper()
        if code and code in tokens:
            return st

    # 2. Ordinal match
    for pattern, idx in _ORDINAL_PATTERNS:
        if pattern.search(user_text) and 0 <= idx < len(candidates):
            return candidates[idx]

    # 3. Station name / display name substring match
    for st in candidates:
        for field_name in ("display_name", "station_name", "city"):
            val = str(st.get(field_name) or "").strip().lower()
            if len(val) >= 3 and (val in lowered or any(w in lowered for w in val.split() if len(w) >= 4)):
                return st

    return None


def _parse_train_time_ist(
    raw_time: Any,
    *,
    journey_date: str,
    tz: ZoneInfo,
) -> datetime | None:
    """Parse an HH:MM or ISO-8601 departure/arrival time into an IST datetime."""
    if not raw_time or not isinstance(raw_time, str):
        return None
    text = raw_time.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt.astimezone(tz)
    except ValueError:
        pass

    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        second = int(m.group(3) or 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            base = datetime.fromisoformat(f"{journey_date}T00:00:00").replace(tzinfo=tz)
            return base.replace(hour=hour, minute=minute, second=second)
    return None


def filter_trains_by_time_window(
    trains: list[dict[str, Any]],
    *,
    now_ist: datetime,
    journey_date: str,
    timezone_name: str = "Asia/Kolkata",
    past_hours: float = 1.0,
    future_hours: float = 5.0,
) -> dict[str, list[dict[str, Any]]]:
    """Split trains into active window [now - 1h, now + 5h], later (> +5h), and past (< -1h)."""
    tz = ZoneInfo(timezone_name)
    now_local = now_ist.astimezone(tz) if now_ist.tzinfo else now_ist.replace(tzinfo=tz)
    min_dt = now_local - timedelta(hours=past_hours)
    max_dt = now_local + timedelta(hours=future_hours)

    window_trains: list[dict[str, Any]] = []
    later_trains: list[dict[str, Any]] = []
    past_trains: list[dict[str, Any]] = []

    for train in trains:
        t_date = str(train.get("_query_date") or journey_date)
        dep_dt = _parse_train_time_ist(
            train.get("departure_time") or train.get("scheduled_time"),
            journey_date=t_date,
            tz=tz,
        )
        if dep_dt is None:
            window_trains.append(train)
            continue

        # If journey_date is today and dep_dt is > 1h in the past, exclude from active window
        if dep_dt < min_dt:
            past_trains.append(train)
        elif dep_dt <= max_dt:
            window_trains.append(train)
        else:
            later_trains.append(train)

    return {
        "window_trains": window_trains,
        "later_trains": later_trains,
        "past_trains": past_trains,
    }


def format_human_time_ist(raw_time: Any, *, timezone_name: str = "Asia/Kolkata") -> str | None:
    """Format an ISO-8601 or HH:MM time string into natural 12-hour speech text (e.g. '7:30 PM')."""
    if not raw_time or not isinstance(raw_time, str):
        return None
    text = raw_time.strip()
    if not text:
        return None
    tz = ZoneInfo(timezone_name)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        dt = dt.astimezone(tz)
        return dt.strftime("%I:%M %p").lstrip("0")
    except ValueError:
        pass
    m = re.match(r"^(\d{1,2}):(\d{2})", text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            suffix = "AM" if hour < 12 else "PM"
            h12 = hour % 12 or 12
            return f"{h12}:{minute:02d} {suffix}"
    return None


def summarize_live_status_with_freshness(
    live_result: dict[str, Any],
    *,
    board_result: dict[str, Any] | None = None,
    freshness_threshold_seconds: int = 30,
) -> dict[str, Any]:
    """Extract validated, freshness-checked facts from ``get_train_live_status``."""
    if live_result.get("status") != "success":
        return {"ok": False, "error": live_result.get("error")}

    data = live_result.get("data") or {}
    train_number = data.get("train_number")
    kiosk = data.get("kiosk_station") or {}
    pv_dict = kiosk.get("platform_validation") or {}

    pv = PlatformValidationResult(**pv_dict) if pv_dict else PlatformValidationResult(
        platform_number=None,
        platform_classification="UNAVAILABLE",
        is_within_freshness_target=False,
        train_stops_at_station=bool(kiosk.get("station_found")),
        explanation_code="PLATFORM_NOT_AVAILABLE",
    )

    # Reconcile against station board if available for the same train
    if board_result and board_result.get("status") == "success" and train_number:
        board_trains = (board_result.get("data") or {}).get("trains") or []
        for entry in board_trains:
            if str(entry.get("train_number") or "") == str(train_number):
                pv = reconcile_board_and_status(
                    board_platform=entry.get("platform_number"),
                    status_validation=pv,
                )
                break

    age = pv.source_age_seconds
    is_fresh = age is not None and age <= freshness_threshold_seconds and pv.is_within_freshness_target

    stop = kiosk.get("stop") or {}
    has_arrived = stop.get("has_arrived")
    has_departed = stop.get("has_departed")
    status_upper = str(data.get("status") or "").strip().upper()

    if data.get("is_cancelled"):
        location_state = "CANCELLED"
    elif has_departed is True or status_upper == "DEPARTED":
        location_state = "DEPARTED_STATION"
    elif has_arrived is True and not has_departed:
        location_state = "AT_STATION"
    elif status_upper == "NOT_STARTED":
        location_state = "NOT_STARTED"
    else:
        location_state = "EN_ROUTE_TO_STATION"

    return {
        "ok": True,
        "train_number": train_number,
        "train_name": data.get("train_name"),
        "journey_date": data.get("journey_date"),
        "status": data.get("status"),
        "status_text": data.get("status_text"),
        "train_location_state": location_state,
        "is_cancelled": bool(data.get("is_cancelled")),
        "is_partially_cancelled": bool(data.get("is_partially_cancelled")),
        "is_diverted": bool(data.get("is_diverted")),
        "current_station_code": data.get("current_station_code"),
        "current_station_name": data.get("current_station_name"),
        "next_station_code": data.get("next_station_code"),
        "approaching_station_code": data.get("approaching_station_code"),
        "approaching_station_name": data.get("approaching_station_name"),
        "delay_minutes": data.get("delay_minutes"),
        "kiosk_station_code": kiosk.get("station_code"),
        "kiosk_eta": stop.get("eta"),
        "kiosk_eta_human": format_human_time_ist(stop.get("eta")),
        "kiosk_etd": stop.get("etd"),
        "kiosk_etd_human": format_human_time_ist(stop.get("etd")),
        "kiosk_scheduled_arrival": stop.get("scheduled_arrival"),
        "kiosk_scheduled_departure": stop.get("scheduled_departure"),
        "has_arrived_at_kiosk": has_arrived,
        "has_departed_kiosk": has_departed,
        "train_stops_at_kiosk": pv.train_stops_at_station,
        "platform_number": pv.platform_number,
        "platform_classification": pv.platform_classification,
        "is_platform_fresh": is_fresh,
        "source_age_seconds": age,
        "explanation_code": pv.explanation_code,
        "conflict_detected": pv.conflict_detected,
        "conflict_details": pv.conflict_details,
    }
