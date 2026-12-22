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

from ._client import DiffbotClient
from ._dql import DQLBuildError
from ._format import truncate


class ToolFailure(Exception):
    """A recoverable failure whose message is safe to show to the model."""


class DiffbotToolBase(ToolBase):
    """Read-only, concurrency-safe tool backed by a shared ``DiffbotAsync``."""

    is_read_only = True
    is_concurrency_safe = True
    DEFAULT_MAX_OUTPUT_CHARS = 20_000

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = 30.0,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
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
        self._max_output_chars = max_output_chars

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
        msg = self._client.scrub(msg)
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
