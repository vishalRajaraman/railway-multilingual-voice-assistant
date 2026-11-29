"""Orchestrator-side validation, contextual selection, and 30s freshness enforcement."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from railway_mcp.schemas.inputs import (
    GetStationBoardInput,
    GetTrainLiveStatusInput,
    SearchStationInput,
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
            if _is_blank_or_null(args.get("journey_date")):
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

    return {
        "ok": True,
        "train_number": train_number,
        "train_name": data.get("train_name"),
        "journey_date": data.get("journey_date"),
        "status": data.get("status"),
        "status_text": data.get("status_text"),
        "is_cancelled": bool(data.get("is_cancelled")),
        "is_partially_cancelled": bool(data.get("is_partially_cancelled")),
        "is_diverted": bool(data.get("is_diverted")),
        "current_station_code": data.get("current_station_code"),
        "next_station_code": data.get("next_station_code"),
        "delay_minutes": data.get("delay_minutes"),
        "kiosk_station_code": kiosk.get("station_code"),
        "train_stops_at_kiosk": pv.train_stops_at_station,
        "platform_number": pv.platform_number,
        "platform_classification": pv.platform_classification,
        "is_platform_fresh": is_fresh,
        "source_age_seconds": age,
        "explanation_code": pv.explanation_code,
        "conflict_detected": pv.conflict_detected,
        "conflict_details": pv.conflict_details,
    }
