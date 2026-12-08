"""Input schemas and validation rules for the four atomic MCP tools."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

STATION_CODE_RE = re.compile(r"^[A-Z0-9]{1,8}$")
TRAIN_NUMBER_RE = re.compile(r"^\d{5}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SupportedQuota = Literal["GN", "TQ", "LD", "SS", "PT", "HO", "DP"]
SupportedMatch = Literal["city", "station", "exact"]


class SearchStationInput(BaseModel):
    """Input for ``search_station``."""

    query: str = Field(..., description="Station name, city, code, or alias (1-80 characters).")
    limit: int | None = Field(default=5, ge=1, le=50, description="Maximum station results to return.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        if len(cleaned) > 80:
            raise ValueError("query must be at most 80 characters.")
        return cleaned


class SearchTrainInput(BaseModel):
    """Input for ``search_train``."""

    query: str = Field(..., description="Partial or full train name or number (1-80 characters).")
    limit: int | None = Field(default=5, ge=1, le=50, description="Maximum train results to return.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        if len(cleaned) > 80:
            raise ValueError("query must be at most 80 characters.")
        return cleaned


class SearchTrainsBetweenStationsInput(BaseModel):
    """Input for ``search_trains_between_stations``."""

    from_station: str = Field(
        default="CBE",
        description="Origin station code (defaults to CBE).",
    )
    to_station: str = Field(..., description="Destination station code (e.g. MDU).")
    journey_date: str = Field(
        ...,
        description="Journey date in YYYY-MM-DD format (Asia/Kolkata).",
    )
    quota: SupportedQuota = Field(default="GN", description="Ticket quota (e.g. GN).")
    match: SupportedMatch = Field(default="city", description="Station match mode (e.g. city).")

    @field_validator("from_station", "to_station")
    @classmethod
    def validate_station_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not STATION_CODE_RE.match(cleaned):
            raise ValueError(f"Invalid station code {value!r}; expected 1-8 alphanumeric characters.")
        return cleaned

    @field_validator("journey_date")
    @classmethod
    def validate_journey_date(cls, value: str) -> str:
        cleaned = value.strip()
        if not DATE_RE.match(cleaned):
            raise ValueError("journey_date must be in YYYY-MM-DD format.")
        date.fromisoformat(cleaned)
        return cleaned


class GetStationBoardInput(BaseModel):
    """Input for ``get_station_board``."""

    station_code: str = Field(default="CBE", description="Canonical station code (e.g. CBE).")
    window_hours: int = Field(
        default=4,
        ge=1,
        le=24,
        description="Look-ahead window in hours (RailCore commonly uses 4 or 8).",
    )

    @field_validator("station_code")
    @classmethod
    def validate_station_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not STATION_CODE_RE.match(cleaned):
            raise ValueError(f"Invalid station code {value!r}; expected 1-8 alphanumeric characters.")
        return cleaned


class GetTrainLiveStatusInput(BaseModel):
    """Input for ``get_train_live_status``."""

    train_number: str = Field(..., description="5-digit Indian Railways train number.")
    journey_date: str | None = Field(
        default=None,
        description=(
            "Optional train origin departure date in YYYY-MM-DD (IST). "
            "Note: this is the date the train departs its first station, not necessarily CBE."
        ),
    )
    max_age: int = Field(
        default=0,
        ge=0,
        description="Maximum acceptable RailCore cache age in seconds; 0 requests a fresh read.",
    )

    @field_validator("train_number")
    @classmethod
    def validate_train_number(cls, value: str) -> str:
        cleaned = value.strip()
        if not TRAIN_NUMBER_RE.match(cleaned):
            raise ValueError(f"Invalid train_number {value!r}; expected a 5-digit train number.")
        return cleaned

    @field_validator("journey_date")
    @classmethod
    def validate_journey_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not DATE_RE.match(cleaned):
            raise ValueError("journey_date must be in YYYY-MM-DD format.")
        date.fromisoformat(cleaned)
        return cleaned
