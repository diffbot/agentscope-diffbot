from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from agentscope_diffbot import DiffbotTools

TOKEN = "test-token-S3CRET"

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _no_env_token(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep offline tests independent of the developer's token; live tests need it."""
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.delenv("DIFFBOT_API_TOKEN", raising=False)


@pytest.fixture
def requests_seen() -> list[httpx.Request]:
    return []


def make_transport(
    handler: Handler, seen: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    return httpx.MockTransport(wrapped)


def make_tools(handler: Handler, seen: list[httpx.Request] | None = None, **kw) -> DiffbotTools:
    return DiffbotTools(token=TOKEN, transport=make_transport(handler, seen), retry=False, **kw)


def tool_named(tools: DiffbotTools, name: str):
    return next(t for t in tools.tools() if t.name == name)


def text_of(chunk) -> str:
    return "".join(b.text for b in chunk.content if getattr(b, "type", "") == "text")
