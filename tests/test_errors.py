from __future__ import annotations

import httpx
import pytest
from agentscope.message import ToolResultState

from .conftest import TOKEN, make_tools, text_of, tool_named


def _status(code, **kw):
    return lambda request: httpx.Response(code, **kw)


def _raise(exc):
    def handler(request):
        raise exc

    return handler


CASES = [
    (_status(401, json={"error": "bad"}), "401: check the Diffbot API token"),
    (_status(403, json={"error": "nope"}), "403: check the Diffbot API token"),
    (_status(404, json={"error": "x"}), "404: not found"),
    (_status(429, headers={"retry-after": "7"}, json={"error": "slow"}), "rate limit"),
    (_status(500, json={"error": "boom"}), "API error 500"),
    (_status(200, json={"errorCode": 500, "error": "could not fetch"}), "could not extract"),
    (_raise(httpx.ConnectError("conn failed", request=None)), "Network error"),
    (_raise(httpx.ReadTimeout("slow", request=None)), "timed out"),
    (
        _status(500, text=f"upstream echoed token={TOKEN}"),
        "API error 500",
    ),
]


@pytest.mark.parametrize(("handler", "expected"), CASES)
async def test_errors_are_chunks_without_token(handler, expected, caplog):
    caplog.set_level("DEBUG")
    tools = make_tools(handler)
    chunk = await tool_named(tools, "diffbot_extract")(url="https://a.com")
    assert chunk.state == ToolResultState.ERROR
    assert expected in text_of(chunk)
    assert TOKEN not in text_of(chunk)
    assert TOKEN not in repr(chunk.metadata)
    assert TOKEN not in caplog.text


async def test_rate_limit_includes_retry_after():
    tools = make_tools(_status(429, headers={"retry-after": "7"}, json={}))
    chunk = await tool_named(tools, "diffbot_web_search")(query="x")
    assert "retry after" in text_of(chunk)


async def test_token_in_success_payload_is_scrubbed():
    payload = {
        "search_results": [{"title": "t", "pageUrl": f"https://x?token={TOKEN}", "content": "c"}]
    }
    tools = make_tools(lambda r: httpx.Response(200, json=payload))
    chunk = await tool_named(tools, "diffbot_web_search")(query="x")
    assert chunk.state == ToolResultState.SUCCESS
    assert TOKEN not in text_of(chunk)
    assert TOKEN not in repr(chunk.metadata)
