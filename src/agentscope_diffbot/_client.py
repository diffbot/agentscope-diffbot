"""Shared, lazily created ``DiffbotAsync`` client and token handling."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import weakref
from typing import Any

import httpx
from diffbot import DiffbotAsync, RetryPolicy

TOKEN_ENV_VAR = "DIFFBOT_API_TOKEN"
# Longer than the 30 s Diffbot spends fetching a page, so the client doesn't give up first.
DEFAULT_TIMEOUT = 60.0
# One retry: each attempt after a timeout can repeat paid work.
DEFAULT_MAX_ATTEMPTS = 2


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
    """Shares one ``DiffbotAsync`` per event loop between tools; created lazily on first use."""

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        retry: RetryPolicy | bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = _resolve_token(token)
        self._timeout = timeout
        self._retry = (
            RetryPolicy(max_attempts=DEFAULT_MAX_ATTEMPTS)
            if retry is None or retry is True
            else retry
        )
        self._transport = transport
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, DiffbotAsync] = (
            weakref.WeakKeyDictionary()
        )
        self._lock = threading.Lock()

    async def get(self) -> DiffbotAsync:
        """Return the client for the running event loop, creating it if needed.

        httpx connection pools are bound to the loop that created them.
        """
        loop = asyncio.get_running_loop()
        with self._lock:
            # Open connections can keep a dead loop alive, so drop closed loops explicitly.
            for old in [other for other in self._clients if other.is_closed()]:
                del self._clients[old]
            client = self._clients.get(loop)
            if client is None:
                client = self._clients[loop] = DiffbotAsync(
                    self._token,
                    timeout=self._timeout,
                    retry=self._retry,
                    transport=self._transport,
                )
        return client

    async def close(self) -> None:
        """Close the current event loop's client. Other loops' clients are left alone."""
        with self._lock:
            client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.close()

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
