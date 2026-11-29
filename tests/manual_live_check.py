"""Optional manual live integration check against RailCore.

Run only when a real RAILCORE_KEY is configured in .env or the environment:
    python tests/manual_live_check.py

Writes the formatted JSON responses to manual_live_output.json for easy inspection.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from railway_mcp.config import Settings
from railway_mcp.railcore_client import RailCoreClient
from railway_mcp.tools.routes import run_search_trains_between_stations
from railway_mcp.tools.station_board import run_get_station_board
from railway_mcp.tools.stations import run_search_station
from railway_mcp.tools.train_status import run_get_train_live_status
from railway_mcp.validation import current_ist_date


async def main() -> int:
    settings = Settings.from_env()
    if not settings.railcore_key:
        print("RAILCORE_KEY is not set. Skipping manual live RailCore check.")
        return 0

    today_ist = current_ist_date(settings.railway_timezone)
    client = RailCoreClient(settings)
    try:
        station_res = await run_search_station(client, query="Madurai", limit=3)
        routes_res = await run_search_trains_between_stations(
            client,
            settings,
            from_station=settings.railway_origin_station,
            to_station="MDU",
            journey_date=today_ist,
        )
        board_res = await run_get_station_board(
            client,
            settings,
            station_code=settings.railway_origin_station,
            window_hours=4,
        )

        board_trains = (board_res.get("data") or {}).get("trains") or []
        route_trains = (routes_res.get("data") or {}).get("trains") or []
        sample_train = (
            (board_trains[0].get("train_number") if board_trains else None)
            or (route_trains[0].get("train_number") if route_trains else None)
            or "12676"
        )
        train_res = await run_get_train_live_status(
            client,
            settings,
            train_number=str(sample_train),
            journey_date=today_ist,
            max_age=0,
        )

        output = {
            "checked_at_ist_date": today_ist,
            "search_station": station_res,
            "search_trains_between_stations": routes_res,
            "get_station_board": board_res,
            "get_train_live_status": train_res,
        }
        out_path = REPO_ROOT / "manual_live_output.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved live RailCore results to: {out_path}")
    finally:
        await client.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
