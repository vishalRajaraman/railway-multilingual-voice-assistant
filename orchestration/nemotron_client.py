"""Dedicated async client for NVIDIA Nemotron via NVIDIA NIM (OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from orchestration.config import OrchestratorSettings
from railway_mcp.errors import parse_retry_after, scrub_secrets

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class NemotronClientError(Exception):
    """Safe error raised when NVIDIA NIM inference fails."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool call requested by Nemotron."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class NemotronTurnResult:
    """Parsed assistant turn from NVIDIA NIM."""

    content: str
    tool_calls: list[ToolCallRequest]
    finish_reason: str | None = None
    reasoning: str = ""


def _parse_json_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    raise NemotronClientError(
        "MALFORMED_TOOL_ARGS",
        "The assistant returned invalid tool arguments.",
        retryable=False,
    )


def _try_extract_fallback_tool_call(content: str) -> ToolCallRequest | None:
    """Support structured JSON tool-call fallback if a model emits JSON in content."""
    if not content:
        return None
    candidate_text = content.strip()
    match = _JSON_BLOCK_RE.search(candidate_text)
    if match:
        candidate_text = match.group(1).strip()
    if not candidate_text.startswith("{"):
        return None
    try:
        obj = json.loads(candidate_text)
    except ValueError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and isinstance(obj.get("arguments"), dict):
        return ToolCallRequest(
            id="fallback_call_1",
            name=obj["tool"].strip(),
            arguments=obj["arguments"],
        )
    return None


class NemotronClient:
    """Async OpenAI-compatible client for NVIDIA NIM."""

    def __init__(
        self,
        settings: OrchestratorSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 1,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._max_retries = max(0, max_retries)
        self._sleep = sleep_fn
        self._client = httpx.AsyncClient(
            base_url=settings.nvidia_base_url,
            timeout=httpx.Timeout(settings.nvidia_timeout_seconds),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> NemotronTurnResult:
        if not self._settings.nvidia_api_key:
            raise NemotronClientError(
                "MISSING_NVIDIA_KEY",
                "NVIDIA API key is not configured.",
                retryable=False,
            )

        payload: dict[str, Any] = {
            "model": self._settings.nvidia_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "nvidia.com" in self._settings.nvidia_base_url:
            model_lower = self._settings.nvidia_model.lower()
            if "mistral" in model_lower or "step-" in model_lower:
                payload["reasoning_effort"] = "low"
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif "openrouter.ai" in self._settings.nvidia_base_url:
            payload["reasoning"] = {"effort": "low", "exclude": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = True

        headers = {
            "Authorization": f"Bearer {self._settings.nvidia_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if "openrouter.ai" in self._settings.nvidia_base_url:
            headers["X-Title"] = "Railway Multilingual Voice Assistant"

        attempt = 0
        last_error: NemotronClientError | None = None

        while attempt <= self._max_retries:
            try:
                response = await self._client.post(
                    "/chat/completions", json=payload, headers=headers
                )
            except httpx.TimeoutException:
                last_error = NemotronClientError(
                    "NVIDIA_TIMEOUT",
                    "The language model took too long to respond.",
                    retryable=True,
                )
            except httpx.RequestError as exc:
                safe = scrub_secrets(str(exc), secrets=(self._settings.nvidia_api_key,))
                logger.warning("nvidia_request_error", extra={"detail": safe})
                last_error = NemotronClientError(
                    "NVIDIA_UNAVAILABLE",
                    "Could not reach the language model service.",
                    retryable=True,
                )
            else:
                if response.is_success:
                    return self._parse_response(response)

                status = response.status_code
                if status == 401 or status == 403:
                    raise NemotronClientError(
                        "NVIDIA_AUTH_ERROR",
                        "Language model authentication failed.",
                        retryable=False,
                    )
                if status == 404:
                    raise NemotronClientError(
                        "NVIDIA_MODEL_UNAVAILABLE",
                        f"Configured model {self._settings.nvidia_model!r} is unavailable.",
                        retryable=False,
                    )
                if status == 429 or status >= 500:
                    retry_after = parse_retry_after(response.headers.get("retry-after"))
                    last_error = NemotronClientError(
                        "NVIDIA_RATE_LIMITED" if status == 429 else "NVIDIA_UPSTREAM_ERROR",
                        "Language model service is temporarily busy.",
                        retryable=True,
                    )
                    if attempt < self._max_retries:
                        delay = min(retry_after if retry_after is not None else 0.75, 4.0)
                        await self._sleep(delay)
                        attempt += 1
                        continue
                    raise last_error

                raise NemotronClientError(
                    "NVIDIA_BAD_REQUEST",
                    "Language model rejected the request.",
                    retryable=False,
                )

            if attempt >= self._max_retries:
                break
            await self._sleep(0.75 * (attempt + 1))
            attempt += 1

        assert last_error is not None
        raise last_error

    def _parse_response(self, response: httpx.Response) -> NemotronTurnResult:
        try:
            data = response.json()
        except ValueError as exc:
            raise NemotronClientError(
                "NVIDIA_MALFORMED_RESPONSE",
                "Received malformed JSON from the language model.",
                retryable=False,
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise NemotronClientError(
                "NVIDIA_MALFORMED_RESPONSE",
                "Language model returned no choices.",
                retryable=False,
            )

        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            raise NemotronClientError(
                "NVIDIA_MALFORMED_RESPONSE",
                "Language model returned an invalid message object.",
                retryable=False,
            )

        # Intentionally ignore reasoning_content so internal thoughts never reach passengers
        raw_content = message.get("content")
        content = raw_content.strip() if isinstance(raw_content, str) else ""
        raw_reasoning = message.get("reasoning") or message.get("reasoning_content")
        reasoning = raw_reasoning.strip() if isinstance(raw_reasoning, str) else ""

        parsed_tool_calls: list[ToolCallRequest] = []
        raw_tool_calls = message.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for idx, item in enumerate(raw_tool_calls):
                if not isinstance(item, dict):
                    continue
                fn = item.get("function") or {}
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                args = _parse_json_arguments(fn.get("arguments"))
                parsed_tool_calls.append(
                    ToolCallRequest(
                        id=str(item.get("id") or f"call_{idx}"),
                        name=name.strip(),
                        arguments=args,
                    )
                )

        if not parsed_tool_calls and content:
            fallback = _try_extract_fallback_tool_call(content)
            if fallback is not None:
                parsed_tool_calls.append(fallback)
                content = ""

        return NemotronTurnResult(
            content=content,
            tool_calls=parsed_tool_calls,
            finish_reason=choice.get("finish_reason"),
            reasoning=reasoning,
        )
