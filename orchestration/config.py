"""Configuration for the Python backend orchestrator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


def _parse_int(value: str | None, default: int, *, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    if parsed < minimum:
        raise ValueError(f"Expected integer >= {minimum}, got {parsed}")
    return parsed


def _parse_float(value: str | None, default: float, *, minimum: float = 0.5) -> float:
    if value is None or not value.strip():
        return default
    parsed = float(value.strip())
    if parsed < minimum:
        raise ValueError(f"Expected float >= {minimum}, got {parsed}")
    return parsed


@dataclass(frozen=True, repr=False)
class OrchestratorSettings:
    """Server-side configuration for Nemotron, MCP client, Sarvam TTS, and sessions."""

    nvidia_api_key: str | None = field(default=None, repr=False)
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_timeout_seconds: float = 30.0
    openrouter_api_key: str | None = field(default=None, repr=False)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-oss-120b"
    openrouter_timeout_seconds: float = 30.0
    resolver_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    mcp_server_url: str = "http://127.0.0.1:8001/mcp"
    mcp_auth_token: str | None = field(default=None, repr=False)
    mcp_timeout_seconds: float = 25.0
    sarvam_api_key: str | None = field(default=None, repr=False)
    sarvam_tts_url: str = "https://api.sarvam.ai/text-to-speech"
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_tts_speaker: str = "priya"
    sarvam_tts_pace: float = 0.85
    railway_origin_station: str = "CBE"
    railway_timezone: str = "Asia/Kolkata"
    platform_freshness_seconds: int = 30
    session_ttl_seconds: int = 180
    max_tool_iterations: int = 6
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:8000", "http://localhost:8000")

    def __repr__(self) -> str:
        return (
            "OrchestratorSettings("
            f"nvidia_api_key_configured={bool(self.nvidia_api_key)}, "
            f"nvidia_base_url={self.nvidia_base_url!r}, "
            f"nvidia_model={self.nvidia_model!r}, "
            f"mcp_server_url={self.mcp_server_url!r}, "
            f"mcp_auth_token_configured={bool(self.mcp_auth_token)}, "
            f"sarvam_api_key_configured={bool(self.sarvam_api_key)}, "
            f"railway_origin_station={self.railway_origin_station!r}, "
            f"railway_timezone={self.railway_timezone!r}, "
            f"platform_freshness_seconds={self.platform_freshness_seconds}"
            ")"
        )

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.railway_timezone)

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "OrchestratorSettings":
        if load_dotenv_file:
            load_dotenv(override=False)

        mcp_host = (os.getenv("MCP_HOST") or "127.0.0.1").strip()
        connect_host = "127.0.0.1" if mcp_host == "0.0.0.0" else mcp_host
        mcp_port = (os.getenv("MCP_PORT") or "8001").strip()
        default_mcp_url = f"http://{connect_host}:{mcp_port}/mcp"

        raw_cors = os.getenv("CORS_ORIGINS") or "http://127.0.0.1:8000,http://localhost:8000"
        cors_origins = tuple(item.strip() for item in raw_cors.split(",") if item.strip())

        tz_name = (os.getenv("RAILWAY_TIMEZONE") or "Asia/Kolkata").strip()
        ZoneInfo(tz_name)

        openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip() or None
        nvidia_key = (os.getenv("NVIDIA_API_KEY") or "").strip() or None
        llm_api_key = nvidia_key
        llm_base_url = (
            os.getenv("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
        ).strip().rstrip("/")
        llm_model = (
            os.getenv("NVIDIA_MODEL") or "nvidia/nemotron-3.5-lightning-30b-a3b"
        ).strip()
        llm_timeout = _parse_float(os.getenv("NVIDIA_TIMEOUT_SECONDS"), 30.0)

        return cls(
            nvidia_api_key=llm_api_key,
            nvidia_base_url=llm_base_url,
            nvidia_model=llm_model,
            nvidia_timeout_seconds=llm_timeout,
            openrouter_api_key=openrouter_key,
            openrouter_base_url=(
                os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"
            )
            .strip()
            .rstrip("/"),
            openrouter_model=(
                os.getenv("OPENROUTER_MODEL") or "openai/gpt-oss-120b"
            ).strip(),
            openrouter_timeout_seconds=_parse_float(
                os.getenv("OPENROUTER_TIMEOUT_SECONDS"), 30.0
            ),
            resolver_model=(
                os.getenv("NEMOTRON_RESOLVER_MODEL")
                or "nvidia/nemotron-3-ultra-550b-a55b"
            ).strip(),
            mcp_server_url=(os.getenv("MCP_SERVER_URL") or default_mcp_url).strip(),
            mcp_auth_token=(os.getenv("MCP_AUTH_TOKEN") or "").strip() or None,
            mcp_timeout_seconds=_parse_float(os.getenv("MCP_TIMEOUT_SECONDS"), 25.0),
            sarvam_api_key=(os.getenv("SARVAM_API_KEY") or "").strip() or None,
            sarvam_tts_url=(
                os.getenv("SARVAM_TTS_URL") or "https://api.sarvam.ai/text-to-speech"
            ).strip(),
            sarvam_tts_model=(os.getenv("SARVAM_TTS_MODEL") or "bulbul:v3").strip(),
            sarvam_tts_speaker=(os.getenv("SARVAM_TTS_SPEAKER") or "priya").strip(),
            sarvam_tts_pace=min(
                2.0, max(0.5, _parse_float(os.getenv("SARVAM_TTS_PACE"), 0.85))
            ),
            railway_origin_station=(os.getenv("RAILWAY_ORIGIN_STATION") or "CBE")
            .strip()
            .upper(),
            railway_timezone=tz_name,
            platform_freshness_seconds=_parse_int(
                os.getenv("PLATFORM_FRESHNESS_SECONDS"), 30
            ),
            session_ttl_seconds=_parse_int(os.getenv("SESSION_TTL_SECONDS"), 180),
            max_tool_iterations=_parse_int(os.getenv("MAX_TOOL_ITERATIONS"), 6),
            cors_origins=cors_origins,
        )
