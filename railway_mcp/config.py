"""Configuration management for the Railway MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

RailCorePlan = Literal["free", "starter", "growth", "scale", "enterprise"]

SIGNED_PLANS: frozenset[str] = frozenset({"growth", "scale", "enterprise"})
VALID_PLANS: frozenset[str] = frozenset({"free", "starter", "growth", "scale", "enterprise"})


def _parse_int(value: str | None, default: int, *, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    if parsed < minimum:
        raise ValueError(f"Expected integer >= {minimum}, got {parsed}")
    return parsed


def _parse_float(value: str | None, default: float, *, minimum: float = 0.1) -> float:
    if value is None or not value.strip():
        return default
    parsed = float(value.strip())
    if parsed < minimum:
        raise ValueError(f"Expected float >= {minimum}, got {parsed}")
    return parsed


@dataclass(frozen=True, repr=False)
class Settings:
    """Server configuration loaded from environment variables.

    Sensitive fields are excluded from ``__repr__`` to prevent accidental
    credential exposure in logs or tracebacks.
    """

    railcore_base_url: str = "https://ir.railcore.tech/v1"
    railcore_key: str | None = field(default=None, repr=False)
    railcore_plan: RailCorePlan = "free"
    railcore_signing_secret: str | None = field(default=None, repr=False)
    railcore_timeout_seconds: float = 20.0
    railway_origin_station: str = "CBE"
    railway_timezone: str = "Asia/Kolkata"
    platform_freshness_seconds: int = 30
    station_cache_ttl_seconds: int = 30 * 24 * 60 * 60  # 30 days
    mcp_host: str = "0.0.0.0"
    mcp_port: int = 8001
    mcp_auth_token: str | None = field(default=None, repr=False)
    mcp_public_url: str | None = None
    log_level: str = "INFO"

    def __repr__(self) -> str:
        return (
            "Settings("
            f"railcore_base_url={self.railcore_base_url!r}, "
            f"railcore_key_configured={bool(self.railcore_key)}, "
            f"railcore_plan={self.railcore_plan!r}, "
            f"railcore_signing_secret_configured={bool(self.railcore_signing_secret)}, "
            f"railcore_timeout_seconds={self.railcore_timeout_seconds}, "
            f"railway_origin_station={self.railway_origin_station!r}, "
            f"railway_timezone={self.railway_timezone!r}, "
            f"platform_freshness_seconds={self.platform_freshness_seconds}, "
            f"mcp_host={self.mcp_host!r}, "
            f"mcp_port={self.mcp_port}, "
            f"mcp_auth_token_configured={bool(self.mcp_auth_token)}"
            ")"
        )

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.railway_timezone)

    @property
    def requires_hmac_signing(self) -> bool:
        return self.railcore_plan in SIGNED_PLANS

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        """Load settings from environment variables (and optionally ``.env``)."""
        if load_dotenv_file:
            load_dotenv(override=False)

        raw_plan = (os.getenv("RAILCORE_PLAN") or "free").strip().lower()
        if raw_plan not in VALID_PLANS:
            raise ValueError(
                f"Invalid RAILCORE_PLAN {raw_plan!r}. Expected one of {sorted(VALID_PLANS)}."
            )

        timezone_name = (os.getenv("RAILWAY_TIMEZONE") or "Asia/Kolkata").strip()
        ZoneInfo(timezone_name)  # Validate timezone eagerly

        origin_station = (os.getenv("RAILWAY_ORIGIN_STATION") or "CBE").strip().upper()
        base_url = (os.getenv("RAILCORE_BASE_URL") or "https://ir.railcore.tech/v1").strip().rstrip("/")
        railcore_key = (os.getenv("RAILCORE_KEY") or "").strip() or None
        signing_secret = (os.getenv("RAILCORE_SIGNING_SECRET") or "").strip() or None
        mcp_auth_token = (os.getenv("MCP_AUTH_TOKEN") or "").strip() or None
        mcp_public_url = (os.getenv("MCP_PUBLIC_URL") or "").strip() or None
        log_level = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()

        return cls(
            railcore_base_url=base_url,
            railcore_key=railcore_key,
            railcore_plan=raw_plan,  # type: ignore[arg-type]
            railcore_signing_secret=signing_secret,
            railcore_timeout_seconds=_parse_float(
                os.getenv("RAILCORE_TIMEOUT_SECONDS"), 20.0, minimum=0.5
            ),
            railway_origin_station=origin_station,
            railway_timezone=timezone_name,
            platform_freshness_seconds=_parse_int(
                os.getenv("PLATFORM_FRESHNESS_SECONDS"), 30, minimum=1
            ),
            station_cache_ttl_seconds=_parse_int(
                os.getenv("STATION_CACHE_TTL_SECONDS"), 30 * 24 * 60 * 60, minimum=0
            ),
            mcp_host=(os.getenv("MCP_HOST") or "0.0.0.0").strip(),
            mcp_port=_parse_int(os.getenv("MCP_PORT"), 8001, minimum=1),
            mcp_auth_token=mcp_auth_token,
            mcp_public_url=mcp_public_url,
            log_level=log_level,
        )
