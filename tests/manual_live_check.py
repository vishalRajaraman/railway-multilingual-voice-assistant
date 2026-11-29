"""Optional manual live integration check against RailCore.

Run only when a real RAILCORE_KEY is configured in the environment:
    python tests/manual_live_check.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from railway_mcp.config import Settings
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.tools.station_board import run_get_station_board
from railway_mcp.tools.stations import run_search_station


async def main() -> int:
    if not os.getenv("RAILCORE_KEY"):
        print("RAILCORE_KEY is not set. Skipping manual live RailCore check.")
        return 0

    settings = Settings.from_env()
    client = RailCoreClient(settings)
    try:
        station_res = await run_search_station(client, query="Madurai", limit=3)
        board_res = await run_get_station_board(client, settings, station_code="CBE", window_hours=4)
        print("search_station:", json.dumps(station_res, indent=2))
        print("get_station_board:", json.dumps(board_res, indent=2))
    finally:
        await client.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
