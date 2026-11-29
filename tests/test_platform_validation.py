"""Tests for the central 30-second platform freshness and evidence validation."""

from __future__ import annotations

from railway_mcp.validation import reconcile_board_and_status, validate_platform_evidence


def test_platform_age_29_seconds_passes_freshness():
    res = validate_platform_evidence(
        platform_number="3",
        train_stops_at_station=True,
        timing_basis="estimated",
        source_age_seconds=29,
        freshness_threshold_seconds=30,
    )
    assert res.is_within_freshness_target is True
    assert res.platform_classification == "EXPECTED"
    assert res.platform_number == "3"


def test_platform_age_30_seconds_passes_freshness():
    res = validate_platform_evidence(
        platform_number="3",
        train_stops_at_station=True,
        timing_basis="estimated",
        source_age_seconds=30,
        freshness_threshold_seconds=30,
    )
    assert res.is_within_freshness_target is True
    assert res.platform_classification == "EXPECTED"


def test_platform_age_31_seconds_fails_freshness_as_stale():
    res = validate_platform_evidence(
        platform_number="3",
        train_stops_at_station=True,
        timing_basis="reported",
        source_age_seconds=31,
        freshness_threshold_seconds=30,
    )
    assert res.is_within_freshness_target is False
    assert res.platform_classification == "STALE"
    assert res.explanation_code == "PLATFORM_EVIDENCE_STALE"


def test_missing_freshness_timestamp_is_not_treated_as_fresh():
    res = validate_platform_evidence(
        platform_number="4",
        train_stops_at_station=True,
        timing_basis="estimated",
        source_age_seconds=None,
        source_retrieved_at=None,
        upstream_reported_at=None,
    )
    assert res.is_within_freshness_target is False
    assert res.source_age_seconds is None
    assert res.explanation_code == "FRESHNESS_TIMESTAMP_MISSING"


def test_missing_platform_is_never_fabricated():
    res = validate_platform_evidence(
        platform_number=None,
        train_stops_at_station=True,
        source_age_seconds=5,
    )
    assert res.platform_number is None
    assert res.platform_classification == "UNAVAILABLE"
    assert res.explanation_code == "PLATFORM_NOT_AVAILABLE"


def test_expected_platform_is_not_labelled_confirmed():
    res = validate_platform_evidence(
        platform_number="2",
        train_stops_at_station=True,
        timing_basis="predicted",
        source_age_seconds=10,
    )
    assert res.platform_classification == "EXPECTED"
    assert "CONFIRMED" not in res.platform_classification
    assert "CONFIRMED" not in res.explanation_code


def test_board_and_status_disagreement_withholds_definitive_platform():
    status_res = validate_platform_evidence(
        platform_number="2",
        train_stops_at_station=True,
        timing_basis="estimated",
        source_age_seconds=10,
    )
    reconciled = reconcile_board_and_status(
        board_platform="5",
        status_validation=status_res,
    )
    assert reconciled.conflict_detected is True
    assert reconciled.platform_number is None
    assert reconciled.platform_classification == "UNAVAILABLE"
    assert reconciled.explanation_code == "BOARD_STATUS_PLATFORM_CONFLICT"
