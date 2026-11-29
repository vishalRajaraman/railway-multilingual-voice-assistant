"""Central platform freshness, evidence classification, and input validation helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from railway_mcp.schemas.outputs import PlatformClassification, PlatformValidationResult

CANCELLED_STATES: frozenset[str] = frozenset({"cancelled", "canceled", "fully_cancelled"})
PARTIAL_CANCEL_STATES: frozenset[str] = frozenset(
    {"partially_cancelled", "partially_canceled", "partial_cancel"}
)


def parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_age_seconds(
    *,
    explicit_age_seconds: Any = None,
    timestamp_iso: str | None = None,
    now: datetime | None = None,
) -> float | None:
    """Return a non-negative age in seconds from an explicit numeric age or timestamp.

    Returns ``None`` if neither is valid. Negative or non-finite values are rejected.
    """
    if explicit_age_seconds is not None and not isinstance(explicit_age_seconds, bool):
        try:
            age = float(explicit_age_seconds)
            if age >= 0:
                return age
        except (TypeError, ValueError):
            pass

    parsed = parse_iso_timestamp(timestamp_iso)
    if parsed is not None:
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        delta = (reference.astimezone(timezone.utc) - parsed).total_seconds()
        return max(0.0, delta)

    return None


def normalize_platform_number(raw_platform: Any) -> str | None:
    """Normalize a raw platform field, returning ``None`` when absent or blank."""
    if raw_platform is None:
        return None
    text = str(raw_platform).strip()
    if not text or text.lower() in {"none", "null", "na", "n/a", "-", "--", "tbd"}:
        return None
    return text


def is_train_stopping(station_entry: dict[str, Any]) -> bool:
    """Determine whether a train stops at the given station entry.

    Treats explicit ``is_stopping=False`` or passing/non-stop ``stop_type`` values
    as non-stopping. Defaults to ``True`` only if stop indicators do not mark it as passing.
    """
    if "is_stopping" in station_entry and station_entry["is_stopping"] is not None:
        return bool(station_entry["is_stopping"])

    stop_type = str(station_entry.get("stop_type") or "").strip().lower()
    if stop_type in {"passing", "pass", "non_stop", "non-stop", "skip", "technical_halt"}:
        return False
    return True


def is_cancelled_status(status: Any, cancellation: Any = None) -> tuple[bool, bool]:
    """Return ``(is_fully_cancelled, is_partially_cancelled)`` from RailCore fields."""
    status_norm = str(status or "").strip().lower().replace(" ", "_")
    if isinstance(cancellation, bool):
        if cancellation:
            return True, False
    elif isinstance(cancellation, dict):
        c_type = str(cancellation.get("type") or cancellation.get("status") or "").strip().lower().replace(" ", "_")
        if (
            cancellation.get("is_cancelled") is True
            or cancellation.get("fully_cancelled") is True
            or c_type in CANCELLED_STATES
        ):
            return True, False
        if cancellation.get("is_partially_cancelled") is True or c_type in PARTIAL_CANCEL_STATES:
            return False, True
    elif isinstance(cancellation, str):
        c_norm = cancellation.strip().lower().replace(" ", "_")
        if c_norm in CANCELLED_STATES:
            return True, False
        if c_norm in PARTIAL_CANCEL_STATES:
            return False, True

    if status_norm in CANCELLED_STATES:
        return True, False
    if status_norm in PARTIAL_CANCEL_STATES:
        return False, True
    return False, False


def _classify_evidence_from_timing_basis(timing_basis: str | None) -> PlatformClassification:
    basis = (timing_basis or "").strip().lower()
    if basis == "reported":
        return "REPORTED"
    if basis == "scheduled":
        return "SCHEDULED"
    return "EXPECTED"


def validate_platform_evidence(
    *,
    platform_number: Any,
    train_stops_at_station: bool,
    timing_basis: str | None = None,
    source_age_seconds: Any = None,
    source_retrieved_at: str | None = None,
    upstream_reported_at: str | None = None,
    freshness_threshold_seconds: int = 30,
    is_cancelled: bool = False,
    now: datetime | None = None,
) -> PlatformValidationResult:
    """Validate platform presence, stopping status, and 30-second freshness target.

    Rules enforced:
    - Non-stopping trains never receive a platform (``NOT_STOPPING``).
    - Cancelled trains never receive actionable platform guidance (``UNAVAILABLE``).
    - Missing platform remains ``UNAVAILABLE`` (never fabricated).
    - Missing/invalid age is never treated as fresh.
    - ``age <= freshness_threshold_seconds`` passes freshness; ``age > freshness_threshold_seconds`` is ``STALE``.
    - ``EXPECTED`` is used whenever a platform exists without explicit ``reported`` or ``scheduled`` evidence.
    """
    computed_age = compute_age_seconds(
        explicit_age_seconds=source_age_seconds,
        timestamp_iso=upstream_reported_at,
        now=now,
    )

    if not train_stops_at_station:
        return PlatformValidationResult(
            platform_number=None,
            platform_classification="NOT_STOPPING",
            is_within_freshness_target=False,
            source_age_seconds=computed_age,
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=upstream_reported_at,
            train_stops_at_station=False,
            explanation_code="TRAIN_DOES_NOT_STOP_AT_STATION",
        )

    if is_cancelled:
        return PlatformValidationResult(
            platform_number=None,
            platform_classification="UNAVAILABLE",
            is_within_freshness_target=False,
            source_age_seconds=computed_age,
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=upstream_reported_at,
            train_stops_at_station=True,
            explanation_code="TRAIN_CANCELLED",
        )

    normalized_platform = normalize_platform_number(platform_number)
    if normalized_platform is None:
        within_target = computed_age is not None and computed_age <= freshness_threshold_seconds
        return PlatformValidationResult(
            platform_number=None,
            platform_classification="UNAVAILABLE",
            is_within_freshness_target=within_target,
            source_age_seconds=computed_age,
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=upstream_reported_at,
            train_stops_at_station=True,
            explanation_code="PLATFORM_NOT_AVAILABLE",
        )

    if computed_age is None:
        return PlatformValidationResult(
            platform_number=normalized_platform,
            platform_classification=_classify_evidence_from_timing_basis(timing_basis),
            is_within_freshness_target=False,
            source_age_seconds=None,
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=upstream_reported_at,
            train_stops_at_station=True,
            explanation_code="FRESHNESS_TIMESTAMP_MISSING",
        )

    if computed_age > freshness_threshold_seconds:
        return PlatformValidationResult(
            platform_number=normalized_platform,
            platform_classification="STALE",
            is_within_freshness_target=False,
            source_age_seconds=computed_age,
            source_retrieved_at=source_retrieved_at,
            upstream_reported_at=upstream_reported_at,
            train_stops_at_station=True,
            explanation_code="PLATFORM_EVIDENCE_STALE",
        )

    classification = _classify_evidence_from_timing_basis(timing_basis)
    explanation = (
        "PLATFORM_REPORTED_WITHIN_TARGET"
        if classification == "REPORTED"
        else "PLATFORM_SCHEDULED_ONLY"
        if classification == "SCHEDULED"
        else "PLATFORM_EXPECTED_WITHIN_TARGET"
    )
    return PlatformValidationResult(
        platform_number=normalized_platform,
        platform_classification=classification,
        is_within_freshness_target=True,
        source_age_seconds=computed_age,
        source_retrieved_at=source_retrieved_at,
        upstream_reported_at=upstream_reported_at,
        train_stops_at_station=True,
        explanation_code=explanation,
    )


def reconcile_board_and_status(
    *,
    board_platform: Any,
    status_validation: PlatformValidationResult,
) -> PlatformValidationResult:
    """Withhold definitive platform guidance if station board and live status disagree."""
    normalized_board = normalize_platform_number(board_platform)
    if (
        normalized_board is not None
        and status_validation.platform_number is not None
        and normalized_board != status_validation.platform_number
    ):
        return PlatformValidationResult(
            platform_number=None,
            platform_classification="UNAVAILABLE",
            is_within_freshness_target=status_validation.is_within_freshness_target,
            source_age_seconds=status_validation.source_age_seconds,
            source_retrieved_at=status_validation.source_retrieved_at,
            upstream_reported_at=status_validation.upstream_reported_at,
            train_stops_at_station=status_validation.train_stops_at_station,
            explanation_code="BOARD_STATUS_PLATFORM_CONFLICT",
            conflict_detected=True,
            conflict_details=(
                f"Station board reports platform {normalized_board}, "
                f"whereas live train status reports platform {status_validation.platform_number}."
            ),
        )
    return status_validation


def current_ist_date(timezone_name: str = "Asia/Kolkata") -> str:
    """Return today's date string (YYYY-MM-DD) in the configured Indian railway timezone."""
    return datetime.now(ZoneInfo(timezone_name)).date().isoformat()
