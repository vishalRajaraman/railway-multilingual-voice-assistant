"""Error definitions, RailCore error mapping, and safe secret scrubbing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# RailCore error codes documented in its API specification
NON_RETRYABLE_RAILCORE_CODES: frozenset[str] = frozenset(
    {
        "VALIDATION_ERROR",
        "MISSING_API_KEY",
        "INVALID_API_KEY",
        "AMBIGUOUS_API_KEY",
        "SIGNATURE_INVALID",
        "SCOPE_MISSING",
        "PLAN_ENDPOINT_DISABLED",
        "CREDITS_EXHAUSTED",
        "API_VERSION_SUNSET",
    }
)

RETRYABLE_RAILCORE_CODES: frozenset[str] = frozenset(
    {
        "RATE_LIMITED",
        "UPSTREAM_UNAVAILABLE",
        "UPSTREAM_TIMEOUT",
        "METERING_UNAVAILABLE",
    }
)

SAFE_ERROR_MESSAGES: dict[str, str] = {
    "CONFIGURATION_ERROR": "Railway data service is not configured properly.",
    "MISSING_API_KEY": "Railway data service credentials are missing.",
    "INVALID_API_KEY": "Railway data service authentication failed.",
    "AMBIGUOUS_API_KEY": "Railway data service authentication configuration is ambiguous.",
    "SIGNATURE_INVALID": "Railway data service request signature was rejected.",
    "HMAC_SIGNING_UNAVAILABLE": "Request signing is required for the configured RailCore plan but is not available.",
    "SCOPE_MISSING": "Railway data service key lacks the required permission scope.",
    "PLAN_ENDPOINT_DISABLED": "This railway data endpoint is not enabled on the current plan.",
    "CREDITS_EXHAUSTED": "Railway data service quota or credits have been exhausted.",
    "RATE_LIMITED": "Railway data service is temporarily rate-limited. Please try again shortly.",
    "API_VERSION_SUNSET": "The configured RailCore API version is no longer supported.",
    "UPSTREAM_UNAVAILABLE": "Live railway data is temporarily unavailable.",
    "UPSTREAM_TIMEOUT": "Live railway data request timed out.",
    "METERING_UNAVAILABLE": "Railway data service metering is temporarily unavailable.",
    "VALIDATION_ERROR": "Invalid railway query parameters.",
    "INVALID_RESPONSE": "Received an invalid or unexpected response from RailCore.",
    "UPSTREAM_ERROR": "Railway data service returned an unexpected error.",
}

_SECRET_PATTERNS = (
    re.compile(r"(X-RailCore-Key\s*[:=]\s*)[^\s,;]+", re.IGNORECASE),
    re.compile(r"(X-RailCore-Signature\s*[:=]\s*)[^\s,;]+", re.IGNORECASE),
    re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)[^\s,;]+", re.IGNORECASE),
    re.compile(r"(rc_(?:live|test|key)_[A-Za-z0-9_\-]+)", re.IGNORECASE),
)


def scrub_secrets(text: str, *, secrets: tuple[str | None, ...] = ()) -> str:
    """Remove known secret values and credential-like patterns from a string."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(r"\1[REDACTED]" if pattern.groups and "rc_" not in pattern.pattern else "[REDACTED]", cleaned)
    return cleaned


@dataclass
class RailCoreClientError(Exception):
    """Structured error raised by the RailCore client or tool validation."""

    code: str
    message: str
    retryable: bool = False
    http_status: int | None = None
    request_id: str | None = None
    retry_after_seconds: float | None = None
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse numeric ``Retry-After`` header seconds if present."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        return None


def map_railcore_http_error(
    status_code: int,
    payload: Any,
    *,
    request_id: str | None = None,
    retry_after_seconds: float | None = None,
) -> RailCoreClientError:
    """Map an HTTP error response from RailCore into a safe ``RailCoreClientError``."""
    upstream_code: str | None = None
    upstream_message: str | None = None

    if isinstance(payload, dict):
        error_obj = payload.get("error") if isinstance(payload.get("error"), dict) else payload
        raw_code = error_obj.get("code") or payload.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            upstream_code = raw_code.strip().upper()
        raw_msg = error_obj.get("message") or payload.get("message") or payload.get("detail")
        if isinstance(raw_msg, str) and raw_msg.strip():
            upstream_message = raw_msg.strip()
        if not request_id:
            rid = payload.get("request_id") or error_obj.get("request_id")
            if isinstance(rid, str) and rid.strip():
                request_id = rid.strip()

    if not upstream_code:
        if status_code == 400 or status_code == 422:
            upstream_code = "VALIDATION_ERROR"
        elif status_code == 401:
            upstream_code = "INVALID_API_KEY"
        elif status_code == 402:
            upstream_code = "CREDITS_EXHAUSTED"
        elif status_code == 403:
            upstream_code = "SCOPE_MISSING"
        elif status_code == 429:
            upstream_code = "RATE_LIMITED"
        elif status_code in (502, 503):
            upstream_code = "UPSTREAM_UNAVAILABLE"
        elif status_code == 504:
            upstream_code = "UPSTREAM_TIMEOUT"
        else:
            upstream_code = "UPSTREAM_ERROR"

    retryable = (
        upstream_code in RETRYABLE_RAILCORE_CODES
        or (upstream_code not in NON_RETRYABLE_RAILCORE_CODES and status_code in (429, 502, 503, 504))
    )

    safe_message = SAFE_ERROR_MESSAGES.get(upstream_code)
    if not safe_message:
        if upstream_code == "VALIDATION_ERROR" and upstream_message:
            safe_message = scrub_secrets(upstream_message)
        else:
            safe_message = SAFE_ERROR_MESSAGES["UPSTREAM_ERROR"]
    elif upstream_code == "VALIDATION_ERROR" and upstream_message:
        safe_message = f"{safe_message} ({scrub_secrets(upstream_message)})"

    return RailCoreClientError(
        code=upstream_code,
        message=safe_message,
        retryable=retryable,
        http_status=status_code,
        request_id=request_id,
        retry_after_seconds=retry_after_seconds,
    )
