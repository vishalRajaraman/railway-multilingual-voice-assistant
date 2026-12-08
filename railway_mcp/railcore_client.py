"""Dedicated asynchronous HTTP client for RailCore APIs."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import httpx

from railway_mcp.auth import RailCoreAuthProvider, RequestSigner
from railway_mcp.config import Settings
from railway_mcp.errors import (
    RailCoreClientError,
    map_railcore_http_error,
    parse_retry_after,
    scrub_secrets,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RailCoreResponse:
    """Wrapper around a successful RailCore JSON response."""

    payload: dict[str, Any]
    request_id: str | None
    retrieved_at: str
    cache_hit: bool = False


class _StationCache:
    """In-memory TTL cache strictly for static station reference lookups."""

    def __init__(self, ttl_seconds: int) -> None:
        self._ttl_seconds = ttl_seconds
        self._entries: dict[tuple[str, int | None], tuple[float, RailCoreResponse]] = {}

    def get(self, query: str, limit: int | None) -> RailCoreResponse | None:
        if self._ttl_seconds <= 0:
            return None
        key = (query.strip().lower(), limit)
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, response = entry
        if time.monotonic() >= expires_at:
            self._entries.pop(key, None)
            return None
        return RailCoreResponse(
            payload=response.payload,
            request_id=response.request_id,
            retrieved_at=response.retrieved_at,
            cache_hit=True,
        )

    def set(self, query: str, limit: int | None, response: RailCoreResponse) -> None:
        if self._ttl_seconds <= 0:
            return
        key = (query.strip().lower(), limit)
        self._entries[key] = (time.monotonic() + self._ttl_seconds, response)

    def clear(self) -> None:
        self._entries.clear()


class RailCoreClient:
    """Stateless, bounded-retry HTTP client for RailCore."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        signer: RequestSigner | None = None,
        max_retries: int = 1,
        max_retry_delay_seconds: float = 5.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._auth = RailCoreAuthProvider(settings, signer=signer)
        self._max_retries = max(0, max_retries)
        self._max_retry_delay_seconds = max(0.0, max_retry_delay_seconds)
        self._sleep = sleep_fn
        self._station_cache = _StationCache(settings.station_cache_ttl_seconds)
        self._client = httpx.AsyncClient(
            base_url=settings.railcore_base_url,
            timeout=httpx.Timeout(settings.railcore_timeout_seconds),
            transport=transport,
        )
        self._transport = transport

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._settings.railcore_base_url,
                timeout=httpx.Timeout(self._settings.railcore_timeout_seconds),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if not self._client.is_closed:
            await self._client.aclose()

    def clear_station_cache(self) -> None:
        self._station_cache.clear()

    async def _get_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> RailCoreResponse:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        attempt = 0
        last_error: RailCoreClientError | None = None

        while attempt <= self._max_retries:
            query_str = str(httpx.QueryParams(clean_params))
            headers = self._auth.build_headers(
                method="GET",
                path=path,
                query=query_str,
                body=b"",
            )
            started = time.monotonic()

            try:
                http_client = self._ensure_client()
                response = await http_client.get(path, params=clean_params, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = RailCoreClientError(
                    code="UPSTREAM_TIMEOUT",
                    message="Live railway data request timed out.",
                    retryable=True,
                )
                logger.warning(
                    "railcore_request_timeout",
                    extra={"path": path, "attempt": attempt + 1, "error": type(exc).__name__},
                )
            except httpx.RequestError as exc:
                safe_detail = scrub_secrets(str(exc), secrets=(self._settings.railcore_key,))
                last_error = RailCoreClientError(
                    code="UPSTREAM_UNAVAILABLE",
                    message="Could not reach RailCore upstream service.",
                    retryable=True,
                    details={"reason": safe_detail},
                )
                logger.warning(
                    "railcore_request_error",
                    extra={"path": path, "attempt": attempt + 1, "error": type(exc).__name__},
                )
            else:
                duration_ms = round((time.monotonic() - started) * 1000, 1)
                request_id = (
                    response.headers.get("x-request-id")
                    or response.headers.get("x-railcore-request-id")
                )

                if response.is_success:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise RailCoreClientError(
                            code="INVALID_RESPONSE",
                            message="Received malformed JSON from RailCore.",
                            retryable=False,
                            http_status=response.status_code,
                            request_id=request_id,
                        ) from exc

                    if not isinstance(payload, dict):
                        raise RailCoreClientError(
                            code="INVALID_RESPONSE",
                            message="Unexpected RailCore response shape (expected JSON object).",
                            retryable=False,
                            http_status=response.status_code,
                            request_id=request_id,
                        )

                    body_rid = payload.get("request_id")
                    if not request_id and isinstance(body_rid, str):
                        request_id = body_rid

                    logger.info(
                        "railcore_request_ok",
                        extra={
                            "path": path,
                            "status_code": response.status_code,
                            "request_id": request_id,
                            "duration_ms": duration_ms,
                        },
                    )
                    return RailCoreResponse(
                        payload=payload,
                        request_id=request_id,
                        retrieved_at=datetime.now(timezone.utc).isoformat(),
                        cache_hit=False,
                    )

                try:
                    error_payload = response.json()
                except ValueError:
                    error_payload = response.text

                retry_after = parse_retry_after(response.headers.get("retry-after"))
                mapped = map_railcore_http_error(
                    response.status_code,
                    error_payload,
                    request_id=request_id,
                    retry_after_seconds=retry_after,
                )
                logger.warning(
                    "railcore_request_failed",
                    extra={
                        "path": path,
                        "status_code": response.status_code,
                        "error_code": mapped.code,
                        "request_id": mapped.request_id,
                        "retryable": mapped.retryable,
                        "duration_ms": duration_ms,
                    },
                )
                if not mapped.retryable:
                    raise mapped
                last_error = mapped

            if attempt >= self._max_retries:
                break

            delay = (
                last_error.retry_after_seconds
                if last_error and last_error.retry_after_seconds is not None
                else 0.5 * (2**attempt)
            )
            await self._sleep(min(delay, self._max_retry_delay_seconds))
            attempt += 1

        assert last_error is not None
        raise last_error

    async def search_stations(self, *, query: str, limit: int | None = 5) -> RailCoreResponse:
        """GET /v1/stations/search (scope: stations:read)."""
        cached = self._station_cache.get(query, limit)
        if cached is not None:
            return cached
        response = await self._get_json(
            "/stations/search",
            params={"q": query, "limit": limit},
        )
        self._station_cache.set(query, limit, response)
        return response

    async def search_trains(self, *, query: str, limit: int | None = 5) -> RailCoreResponse:
        """GET /v1/trains/search (scope: trains:read)."""
        return await self._get_json(
            "/trains/search",
            params={"q": query, "limit": limit},
        )

    async def search_trains_between_stations(
        self,
        *,
        from_station: str,
        to_station: str,
        journey_date: str,
        quota: str = "GN",
        match: str = "city",
    ) -> RailCoreResponse:
        """GET /v1/routes/trains."""
        return await self._get_json(
            "/routes/trains",
            params={
                "from": from_station,
                "to": to_station,
                "date": journey_date,
                "quota": quota,
                "match": match,
            },
        )

    async def get_station_board(
        self,
        *,
        station_code: str,
        window_hours: int = 4,
    ) -> RailCoreResponse:
        """GET /v1/stations/{station_code}/live."""
        return await self._get_json(
            f"/stations/{station_code}/live",
            params={"window_hours": window_hours},
        )

    async def get_train_live_status(
        self,
        *,
        train_number: str,
        journey_date: str | None = None,
        max_age: int = 0,
    ) -> RailCoreResponse:
        """GET /v1/trains/{train_number}/live (scope: live:read)."""
        return await self._get_json(
            f"/trains/{train_number}/live",
            params={
                "date": journey_date,
                "max_age": max_age,
            },
        )
