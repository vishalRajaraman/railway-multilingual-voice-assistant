"""Railway Voice Assistant MCP Server (Streamable HTTP transport)."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from urllib.parse import urlparse

import uvicorn
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse

from railway_mcp.auth import StaticBearerTokenVerifier
from railway_mcp.config import Settings
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.tools.routes import run_search_trains_between_stations
from railway_mcp.tools.station_board import run_get_station_board
from railway_mcp.tools.stations import run_search_station
from railway_mcp.tools.train_status import run_get_train_live_status
from railway_mcp.tools.trains import run_search_train


def configure_logging(level: str = "INFO") -> None:
    """Configure structured, secret-safe logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
        force=True,
    )
    # Prevent httpx from logging full request URLs/headers at DEBUG/INFO unnecessarily
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_mcp_server(
    settings: Settings | None = None,
    *,
    client: RailCoreClient | None = None,
) -> FastMCP:
    """Construct and configure the stateless Railway MCP server."""
    cfg = settings or Settings.from_env()
    owns_client = client is None
    railcore_client = client or RailCoreClient(cfg)

    @asynccontextmanager
    async def lifespan(_server: FastMCP[Any]) -> AsyncIterator[dict[str, Any]]:
        # In stateless_http=True mode, FastMCP enters/exits this lifespan per request,
        # so we must NOT close the shared RailCoreClient here.
        yield {"settings": cfg, "client": railcore_client}

    token_verifier = StaticBearerTokenVerifier(cfg.mcp_auth_token) if cfg.mcp_auth_token else None
    auth_settings = None
    if cfg.mcp_auth_token:
        base_url = cfg.mcp_public_url or f"http://{cfg.mcp_host}:{cfg.mcp_port}"
        auth_settings = AuthSettings(
            issuer_url=AnyHttpUrl(base_url),
            resource_server_url=AnyHttpUrl(base_url),
            required_scopes=["mcp:tools"],
        )

    allowed_hosts = ["127.0.0.1:*", "localhost:*", "0.0.0.0:*", "mcp:*"]
    if cfg.mcp_public_url:
        parsed_public = urlparse(cfg.mcp_public_url)
        if parsed_public.netloc and parsed_public.netloc not in allowed_hosts:
            allowed_hosts.append(parsed_public.netloc)

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
    )

    mcp = FastMCP(
        name="railway-mcp",
        instructions=(
            "Stateless Indian Railway data MCP server backed by RailCore. "
            "Exposes atomic tools for station search, route search, live station board, "
            "and live train status with 30-second platform freshness validation."
        ),
        host=cfg.mcp_host,
        port=cfg.mcp_port,
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        log_level=cfg.log_level,  # type: ignore[arg-type]
        lifespan=lifespan,
        token_verifier=token_verifier,
        auth=auth_settings,
        transport_security=transport_security,
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def health_check(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "railway-mcp",
                "transport": "streamable-http",
                "origin_station": cfg.railway_origin_station,
                "timezone": cfg.railway_timezone,
                "railcore_configured": bool(cfg.railcore_key),
                "mcp_auth_enabled": bool(cfg.mcp_auth_token),
            }
        )

    @mcp.tool(
        name="search_station",
        description=(
            "Resolve a passenger's station name, city, station code, or alias into "
            "canonical Indian Railways station records via RailCore."
        ),
    )
    async def search_station(query: str, limit: int = 5) -> dict[str, Any]:
        return await run_search_station(railcore_client, query=query, limit=limit)

    @mcp.tool(
        name="search_train",
        description=(
            "Search Indian Railway trains by partial or full train name or number "
            "to resolve the 5-digit train_number, source_station_code, and destination_station_code."
        ),
    )
    async def search_train(query: str, limit: int = 5) -> dict[str, Any]:
        return await run_search_train(railcore_client, query=query, limit=limit)

    @mcp.tool(
        name="search_trains_between_stations",
        description=(
            "Find trains operating between two resolved station codes on a journey date "
            "(Asia/Kolkata). Defaults origin to the configured kiosk station (CBE)."
        ),
    )
    async def search_trains_between_stations(
        to_station: str,
        journey_date: str,
        from_station: str | None = None,
        quota: str = "GN",
        match: str = "city",
    ) -> dict[str, Any]:
        return await run_search_trains_between_stations(
            railcore_client,
            cfg,
            from_station=from_station,
            to_station=to_station,
            journey_date=journey_date,
            quota=quota,
            match=match,
        )

    @mcp.tool(
        name="get_station_board",
        description=(
            "Retrieve the live arrival/departure board for a station within a time window. "
            "Defaults to the configured kiosk station (CBE)."
        ),
    )
    async def get_station_board(
        station_code: str | None = None,
        window_hours: int = 4,
    ) -> dict[str, Any]:
        return await run_get_station_board(
            railcore_client,
            cfg,
            station_code=station_code,
            window_hours=window_hours,
        )

    @mcp.tool(
        name="get_train_live_status",
        description=(
            "Retrieve live running status, cancellation/diversion flags, and 30-second "
            "freshness-validated platform evidence at the kiosk station (CBE) for a train run."
            "this tool used to get the live current data of the train ,use this when u know abt  the details of the train"
        ),
    )
    async def get_train_live_status(
        train_number: str,
        journey_date: str | None = None,
        max_age: int = 0,
    ) -> dict[str, Any]:
        return await run_get_train_live_status(
            railcore_client,
            cfg,
            train_number=train_number,
            journey_date=journey_date,
            max_age=max_age,
        )

    return mcp


def main() -> None:
    """Run the Railway MCP server using Streamable HTTP transport."""
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    logger.info("starting_railway_mcp_server", extra={"settings": repr(settings)})

    mcp = create_mcp_server(settings)
    app = mcp.streamable_http_app()
    uvicorn.run(
        app,
        host=settings.mcp_host,
        port=settings.mcp_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
