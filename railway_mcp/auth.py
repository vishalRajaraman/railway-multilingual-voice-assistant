"""Authentication helpers for RailCore upstream requests and MCP client bearer auth."""

from __future__ import annotations

import hmac
from typing import Protocol

from mcp.server.auth.provider import AccessToken, TokenVerifier

from railway_mcp.config import Settings
from railway_mcp.errors import RailCoreClientError


class RequestSigner(Protocol):
    """Protocol for pluggable RailCore HMAC-SHA256 request signing."""

    def build_signed_headers(
        self,
        *,
        method: str,
        path: str,
        query: str,
        body: bytes,
    ) -> dict[str, str]:
        """Return ``X-RailCore-Timestamp``, ``X-RailCore-Nonce``, and ``X-RailCore-Signature``."""


class RailCoreAuthProvider:
    """Constructs RailCore authentication headers safely.

    Always sends at most one API key header (``X-RailCore-Key``).
    Never sends multiple alternative API-key headers simultaneously.
    """

    def __init__(self, settings: Settings, signer: RequestSigner | None = None) -> None:
        self._settings = settings
        self._signer = signer

    def build_headers(
        self,
        *,
        method: str = "GET",
        path: str = "",
        query: str = "",
        body: bytes = b"",
    ) -> dict[str, str]:
        if not self._settings.railcore_key:
            raise RailCoreClientError(
                code="MISSING_API_KEY",
                message="RailCore API key is not configured. Set RAILCORE_KEY in the server environment.",
                retryable=False,
            )

        headers: dict[str, str] = {
            "X-RailCore-Key": self._settings.railcore_key,
            "Accept": "application/json",
        }

        if self._settings.requires_hmac_signing:
            if not self._settings.railcore_signing_secret:
                raise RailCoreClientError(
                    code="CONFIGURATION_ERROR",
                    message=(
                        f"RailCore plan {self._settings.railcore_plan!r} requires HMAC signing, "
                        "but RAILCORE_SIGNING_SECRET is not configured."
                    ),
                    retryable=False,
                )
            if self._signer is None:
                # Per project rules: never implement signing with guessed canonicalization rules.
                raise RailCoreClientError(
                    code="HMAC_SIGNING_UNAVAILABLE",
                    message=(
                        f"RailCore plan {self._settings.railcore_plan!r} requires HMAC-SHA256 signing, "
                        "and a verified RequestSigner implementation must be configured."
                    ),
                    retryable=False,
                )
            signed_headers = self._signer.build_signed_headers(
                method=method,
                path=path,
                query=query,
                body=body,
            )
            headers.update(signed_headers)

        return headers


class StaticBearerTokenVerifier(TokenVerifier):
    """Constant-time bearer token verifier for service-to-service MCP auth."""

    def __init__(self, expected_token: str) -> None:
        if not expected_token:
            raise ValueError("expected_token must not be empty")
        self._expected_token = expected_token

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token:
            return None
        if hmac.compare_digest(token.encode("utf-8"), self._expected_token.encode("utf-8")):
            return AccessToken(
                token=token,
                client_id="railway-orchestrator",
                scopes=["mcp:tools"],
            )
        return None
