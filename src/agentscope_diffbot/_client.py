"""Shared, lazily created ``DiffbotAsync`` client and token handling."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any

import httpx
from diffbot import DiffbotAsync, RetryPolicy

TOKEN_ENV_VAR = "DIFFBOT_API_TOKEN"


_TOKEN_QUERY = re.compile(r"([?&]token=)[^&\s\"']+")


class _RedactTokenFilter(logging.Filter):
    """Diffbot's extract/KG endpoints take the token as a query parameter and httpx logs
    request URLs at INFO, so redact it from the ``httpx`` logger's records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed record, leave untouched
            return True
        if "token=" in message:
            record.msg = _TOKEN_QUERY.sub(r"\1***", message)
            record.args = ()
        return True


def _install_log_filter() -> None:
    logger = logging.getLogger("httpx")
    if not any(isinstance(f, _RedactTokenFilter) for f in logger.filters):
        logger.addFilter(_RedactTokenFilter())


_install_log_filter()


class MissingTokenError(ValueError):
    """Raised when no Diffbot API token was provided."""


def _resolve_token(token: str | None) -> str:
    """Explicit argument wins; otherwise the ``DIFFBOT_API_TOKEN`` environment variable.

    Deliberately reads nothing else (no files, no SDK token resolution).
    """
    candidate = (token or "").strip() or os.environ.get(TOKEN_ENV_VAR, "").strip()
    if not candidate:
        raise MissingTokenError(f"No Diffbot API token: pass token=... or set {TOKEN_ENV_VAR}.")
    return candidate


class DiffbotClient:
    """Shares one ``DiffbotAsync`` between tools; created lazily on first use."""

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = 30.0,
        retry: RetryPolicy | bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = _resolve_token(token)
        self._timeout = timeout
        self._retry = retry
        self._transport = transport
        self._client: DiffbotAsync | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def get(self) -> DiffbotAsync:
        """Return the shared client, recreating it if the event loop changed.

        httpx connection pools are bound to the loop that created them.
        """
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            # A client that belongs to another loop is dropped, not closed.
            self._client = DiffbotAsync(
                self._token,
                timeout=self._timeout,
                retry=self._retry,
                transport=self._transport,
            )
            self._loop = loop
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._loop is asyncio.get_running_loop():
            await self._client.close()
        self._client = None
        self._loop = None

    def scrub(self, value: Any) -> Any:
        """Recursively replace the token in strings, dicts and lists with ``***``."""
        if isinstance(value, str):
            return value.replace(self._token, "***")
        if isinstance(value, dict):
            return {self.scrub(k): self.scrub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.scrub(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.scrub(v) for v in value)
        return value

    def __repr__(self) -> str:
        return "DiffbotClient(token=***)"
