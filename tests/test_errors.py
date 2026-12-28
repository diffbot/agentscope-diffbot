from __future__ import annotations

import httpx
import pytest
from agentscope.message import ToolResultState

from agentscope_diffbot import DiffbotTools

from .conftest import TOKEN, make_tools, make_transport, text_of, tool_named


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


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("diffbot_web_search", {"query": "x"}),
        ("diffbot_organization_search", {"name": "x"}),
        ("diffbot_news_search", {"mentions": "x"}),
        ("diffbot_kg_query", {"query": "type:Person"}),
    ],
)
async def test_missing_result_list_is_an_error_but_empty_is_not(tool, args):
    tools = make_tools(_status(200, json={"error": "upstream broke"}), include_kg_query=True)
    chunk = await tool_named(tools, tool)(**args)
    assert chunk.state == ToolResultState.ERROR
    assert "upstream broke" in text_of(chunk)
    tools = make_tools(_status(200, json={"data": [], "search_results": []}), include_kg_query=True)
    chunk = await tool_named(tools, tool)(**args)
    assert chunk.state == ToolResultState.SUCCESS


def _sse(*lines):
    return _status(200, text="".join(f"{line}\n\n" for line in lines))


@pytest.mark.parametrize(
    "lines",
    [
        ["data: [DONE]"],
        ['data: {"error": "boom"}', "data: [DONE]"],
        ['data: {"choices":[{"delta":{"content":"<think>hm</think>"}}]}', "data: [DONE]"],
    ],
)
async def test_empty_answer_is_an_error(lines):
    chunk = await tool_named(make_tools(_sse(*lines)), "diffbot_llm_ask")(question="q")
    assert chunk.state == ToolResultState.ERROR
    assert "empty answer" in text_of(chunk)


async def test_think_block_is_removed():
    handler = _sse(
        'data: {"choices":[{"delta":{"content":"<think>a\\nb</think>\\n\\nYes."}}]}',
        "data: [DONE]",
    )
    chunk = await tool_named(make_tools(handler), "diffbot_llm_ask")(question="q")
    assert text_of(chunk) == "Yes."
    assert chunk.metadata["answer"] == "Yes."


@pytest.mark.parametrize(
    ("tool", "args", "handler", "expected"),
    [
        (
            "diffbot_web_search",
            {"query": "x"},
            _status(200, text="<html>"),
            "unexpected response",
        ),
        (
            "diffbot_extract",
            {"url": "https://a.com"},
            _status(200, text="null"),
            "unexpected response",
        ),
        (
            "diffbot_web_search",
            {"query": "x"},
            _raise(httpx.InvalidURL(f"too long ?token={TOKEN}")),
            "invalid URL",
        ),
        ("diffbot_web_search", {"query": "x" * 70_000}, _status(200), "Invalid arguments"),
        ("diffbot_llm_ask", {"question": "x" * 10_001}, _status(200), "Invalid arguments"),
        ("diffbot_kg_query", {"query": "x" * 10_001}, _status(200), "Invalid arguments"),
        ("diffbot_extract", {"url": "https://a.com/" + "x" * 70_000}, _status(200), "url must"),
        (
            "diffbot_web_search",
            {"query": "x"},
            _status(500, json={"message": TOKEN * 5000}),
            "API error 500",
        ),
    ],
)
async def test_failures_are_short_chunks_without_token(tool, args, handler, expected):
    chunk = await tool_named(make_tools(handler, include_kg_query=True), tool)(**args)
    assert chunk.state == ToolResultState.ERROR
    assert expected in text_of(chunk)
    assert len(text_of(chunk)) < 1_100
    assert len(chunk.metadata["error"]) < 1_100
    assert TOKEN not in text_of(chunk)


def _default_tools(handler, seen):
    """Default retry and timeout settings (``make_tools`` disables retries)."""
    return DiffbotTools(token=TOKEN, transport=make_transport(handler, seen))


async def test_timeout_is_retried_once_by_default():
    seen: list[httpx.Request] = []
    tools = _default_tools(_raise(httpx.ReadTimeout("slow")), seen)
    chunk = await tool_named(tools, "diffbot_web_search")(query="x")
    assert "timed out" in text_of(chunk)
    assert len(seen) == 2


async def test_extract_timeouts():
    seen: list[httpx.Request] = []
    tools = _default_tools(_status(200, json={"objects": [{"text": "b"}]}), seen)
    await tool_named(tools, "diffbot_extract")(url="https://a.com")
    assert seen[0].url.params["timeout"] == "30000"
    assert seen[0].extensions["timeout"]["read"] == 60.0
