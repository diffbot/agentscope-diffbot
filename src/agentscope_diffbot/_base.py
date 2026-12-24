"""Common base class for all Diffbot tools."""

from __future__ import annotations

from typing import Any

import httpx
import jsonschema
from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import PermissionBehavior, PermissionContext, PermissionDecision
from agentscope.tool import ToolBase, ToolChunk
from diffbot import (
    APIError,
    AuthError,
    DiffbotAsync,
    DiffbotError,
    ExtractionError,
    NotFoundError,
    RateLimitError,
    RetryPolicy,
)

from ._client import DEFAULT_TIMEOUT, DiffbotClient
from ._dql import DQLBuildError
from ._format import truncate


class ToolFailure(Exception):
    """A recoverable failure whose message is safe to show to the model."""


MAX_ERROR_CHARS = 1_000


def require_list(raw: Any, key: str) -> list[Any]:
    """``raw[key]``, failing if it is missing so an error body never reads as "no results"."""
    value = raw.get(key) if isinstance(raw, dict) else None
    if not isinstance(value, list):
        message = "Diffbot returned an unexpected response (no result list)."
        detail = (raw.get("error") or raw.get("message")) if isinstance(raw, dict) else None
        if isinstance(detail, str):
            message += f" {detail}"
        raise ToolFailure(message)
    return value


def check_max_output_chars(value: int) -> int:
    if value < 1:
        raise ValueError("max_output_chars must be at least 1")
    return value


class DiffbotToolBase(ToolBase):
    """Read-only, concurrency-safe tool backed by a shared ``DiffbotAsync``."""

    is_read_only = True
    is_concurrency_safe = True
    DEFAULT_MAX_OUTPUT_CHARS = 20_000

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        include_raw: bool = False,
        retry: RetryPolicy | bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: DiffbotClient | None = None,
        middlewares: Any = None,
    ) -> None:
        super().__init__(middlewares=middlewares)
        self._client = client or DiffbotClient(
            token, timeout=timeout, retry=retry, transport=transport
        )
        self._owns_client = client is None
        self._max_output_chars = check_max_output_chars(max_output_chars)
        self._include_raw = include_raw

    def _metadata(self, summary: dict[str, Any], raw: Any) -> dict[str, Any]:
        """``summary``, plus the full Diffbot response only if ``include_raw`` was set."""
        return {**summary, "diffbot": raw} if self._include_raw else summary

    async def check_permissions(
        self, tool_input: dict, context: PermissionContext
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message=f"{self.name} is a read-only Diffbot lookup.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        try:
            jsonschema.validate(kwargs, self.input_schema)
        except jsonschema.ValidationError as e:
            return self._error(f"Invalid arguments for {self.name}: {e.message}")
        try:
            db = await self._client.get()
            text, metadata = await self._run(db, kwargs)
        except (DQLBuildError, ToolFailure) as e:
            return self._error(str(e))
        except AuthError as e:
            return self._error(f"Diffbot returned {e.status_code}: check the Diffbot API token.")
        except RateLimitError as e:
            msg = "Diffbot rate limit reached (429)"
            if e.retry_after:
                msg += f"; retry after {e.retry_after}s"
            return self._error(msg)
        except NotFoundError:
            return self._error("Diffbot returned 404: not found.")
        except APIError as e:
            return self._error(
                f"Diffbot API error {e.status_code}: {e.message or 'request failed'}"
            )
        except ExtractionError as e:
            return self._error(f"Diffbot could not extract this page ({e.error_code}): {e.error}")
        except DiffbotError as e:
            return self._error(str(e))
        except httpx.TimeoutException:
            return self._error("Diffbot request timed out; try again or raise the timeout.")
        except httpx.HTTPError as e:
            return self._error(f"Network error contacting Diffbot ({type(e).__name__}).")
        except httpx.InvalidURL:
            return self._error("The request is too long or has an invalid URL.")
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            # E.g. a 200 response that is not JSON, or not the expected shape.
            return self._error("Diffbot returned an unexpected response.")
        scrub = self._client.scrub
        return ToolChunk(
            content=[TextBlock(text=truncate(scrub(text), self._max_output_chars))],
            state=ToolResultState.SUCCESS,
            is_last=True,
            metadata=scrub(metadata),
        )

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def _error(self, msg: str) -> ToolChunk:
        msg = truncate(self._client.scrub(msg), MAX_ERROR_CHARS)
        return ToolChunk(
            content=[TextBlock(text=msg)],
            state=ToolResultState.ERROR,
            is_last=True,
            metadata={"error": msg},
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(token=***)"
