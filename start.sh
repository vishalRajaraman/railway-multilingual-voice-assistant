#!/usr/bin/env bash
set -e

# Start MCP server in the background on localhost:8001
python -m railway_mcp.server &

# Wait briefly for MCP server to initialize
sleep 2

# Start FastAPI web app on the port Render assigns ($PORT)
exec python -m uvicorn speech_to_text:app --host 0.0.0.0 --port "${PORT:-8000}"