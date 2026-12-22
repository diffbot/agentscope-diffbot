from __future__ import annotations

import json

import httpx
import jsonschema
import pytest
from agentscope.message import ToolResultState

from agentscope_diffbot import (
    DiffbotKGQuery,
    DiffbotTools,
    DiffbotWebSearch,
)

from .conftest import TOKEN, make_tools, text_of, tool_named

SSE = (
    'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
    "data: [DONE]\n\n"
)


def _json(payload):
    return lambda request: httpx.Response(200, json=payload)


async def test_web_search(requests_seen):
    payload = {
        "query": ["x"],
        "search_results": [
            {"title": "Diffbot", "pageUrl": "https://diffbot.com", "content": "KG", "date": "2024"}
        ],
    }
    tools = make_tools(_json(payload), requests_seen)
    chunk = await tool_named(tools, "diffbot_web_search")(query="diffbot", num_results=3)
    req = requests_seen[0]
    assert req.method == "GET"
    assert req.url.host == "llm.diffbot.com"
    assert req.url.path == "/api/v1/web_search"
    assert req.url.params["text"] == "diffbot"
    assert req.url.params["size"] == "3"
    assert chunk.state == ToolResultState.SUCCESS
    assert "https://diffbot.com" in text_of(chunk)
    assert chunk.metadata["diffbot"] == payload


async def test_extract_analyze_markdown(requests_seen):
    payload = {
        "objects": [
            {"type": "article", "title": "Hi", "pageUrl": "https://a.com/x", "markdown": "# Body"}
        ]
    }
    tools = make_tools(_json(payload), requests_seen)
    chunk = await tool_named(tools, "diffbot_extract")(url="https://a.com/x")
    req = requests_seen[0]
    assert req.url.host == "api.diffbot.com"
    assert req.url.path == "/v3/analyze"
    assert req.url.params["url"] == "https://a.com/x"
    assert req.url.params["mode"] == "llm"
    text = text_of(chunk)
    assert chunk.state == ToolResultState.SUCCESS
    assert "# Hi" in text and "# Body" in text and "https://a.com/x" in text


async def test_extract_other_page_type_has_no_llm_mode(requests_seen):
    payload = {
        "objects": [{"title": "T", "pageUrl": "https://a.com", "text": "body", "html": "<p>"}]
    }
    tools = make_tools(_json(payload), requests_seen)
    chunk = await tool_named(tools, "diffbot_extract")(url="https://a.com", page_type="article")
    req = requests_seen[0]
    assert req.url.path == "/v3/article"
    assert "mode" not in req.url.params
    assert chunk.state == ToolResultState.SUCCESS
    assert "<p>" not in text_of(chunk)


async def test_extract_no_objects():
    tools = make_tools(_json({"objects": []}))
    chunk = await tool_named(tools, "diffbot_extract")(url="https://a.com")
    assert chunk.state == ToolResultState.ERROR
    assert "no content" in text_of(chunk)


DQL_PAYLOAD = {
    "hits": 42,
    "data": [
        {
            "score": 1,
            "entity": {
                "name": "Diffbot",
                "homepageUri": "diffbot.com",
                "nbEmployees": 80,
                "location": {"city": {"name": "Menlo Park"}, "country": {"name": "USA"}},
                "type": "Organization",
                "title": "Dr",
                "pageUrl": "https://news.example/a",
            },
        }
    ],
}


@pytest.mark.parametrize(
    ("tool", "args", "clauses", "expect"),
    [
        (
            "diffbot_organization_search",
            {"name": "Diffbot", "size": 1},
            ['name:"Diffbot"', "type:Organization"],
            "Menlo Park",
        ),
        (
            "diffbot_person_search",
            {"employer": "Diffbot"},
            ["type:Person", 'employments.employer.name:"Diffbot"'],
            "Found 1 people",
        ),
        (
            "diffbot_news_search",
            {"mentions": "Diffbot"},
            ["type:Article", "sortBy:date"],
            "news.example",
        ),
    ],
)
async def test_dql_tools(requests_seen, tool, args, clauses, expect):
    tools = make_tools(_json(DQL_PAYLOAD), requests_seen)
    chunk = await tool_named(tools, tool)(**args)
    req = requests_seen[0]
    assert req.method == "POST"
    assert req.url.host == "kg.diffbot.com"
    assert req.url.path == "/kg/v3/dql"
    body = json.loads(req.content)
    for clause in clauses:
        assert clause in body["query"]
    assert body["size"] == args.get("size", 10)
    assert chunk.state == ToolResultState.SUCCESS
    assert expect in text_of(chunk)
    assert "42 total matches" in text_of(chunk)
    assert chunk.metadata["dql"] == body["query"]
    assert chunk.metadata["diffbot"] == DQL_PAYLOAD


async def test_dql_tool_filter_error_makes_no_request(requests_seen):
    tools = make_tools(_json(DQL_PAYLOAD), requests_seen)
    chunk = await tool_named(tools, "diffbot_organization_search")(name="a\nb")
    assert chunk.state == ToolResultState.ERROR
    assert "single line" in text_of(chunk)
    assert requests_seen == []


async def test_kg_query(requests_seen):
    tools = make_tools(_json(DQL_PAYLOAD), requests_seen, include_kg_query=True)
    chunk = await tool_named(tools, "diffbot_kg_query")(query="type:Person", size=5, **{"from": 20})
    body = json.loads(requests_seen[0].content)
    assert body["query"] == "type:Person"
    assert body["size"] == 5
    assert body["from"] == 20
    assert chunk.state == ToolResultState.SUCCESS


def _sse(request):
    return httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})


async def test_llm_ask_sse(requests_seen):
    tools = make_tools(_sse, requests_seen)
    chunk = await tool_named(tools, "diffbot_llm_ask")(question="hi?")
    req = requests_seen[0]
    assert req.method == "POST"
    assert req.url.host == "llm.diffbot.com"
    body = json.loads(req.content)
    assert body["model"] == "diffbot-small-xl"
    assert body["messages"][-1] == {"role": "user", "content": "hi?"}
    assert text_of(chunk) == "Hello"
    assert chunk.state == ToolResultState.SUCCESS


async def test_llm_ask_json_schema():
    sse = 'data: {"choices":[{"delta":{"content":"{\\"a\\": 1}"}}]}\n\ndata: [DONE]\n\n'
    tools = make_tools(
        lambda r: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    )
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    chunk = await tool_named(tools, "diffbot_llm_ask")(question="q", json_schema=schema)
    assert json.loads(text_of(chunk)) == {"a": 1}
    assert chunk.metadata["answer"] == {"a": 1}


async def test_truncation():
    payload = {"search_results": [{"title": "t", "pageUrl": "u", "content": "x" * 900}] * 20}
    tools = make_tools(_json(payload), max_output_chars=200)
    chunk = await tool_named(tools, "diffbot_web_search")(query="q")
    assert text_of(chunk).endswith("…[truncated]")
    assert len(text_of(chunk)) < 300


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("diffbot_web_search", {}),
        ("diffbot_web_search", {"query": "x", "bogus": 1}),
        ("diffbot_web_search", {"query": "x", "num_results": 99}),
        ("diffbot_extract", {"url": "ftp://x"}),
        ("diffbot_llm_ask", {}),
        ("diffbot_news_search", {"language": "english"}),
    ],
)
async def test_schema_validation_blocks_request(requests_seen, tool, args):
    tools = make_tools(_json({}), requests_seen)
    chunk = await tool_named(tools, tool)(**args)
    assert chunk.state == ToolResultState.ERROR
    assert "Invalid arguments" in text_of(chunk)
    assert requests_seen == []


def test_schemas_are_valid():
    tools = DiffbotTools(token=TOKEN, include_kg_query=True).tools()
    assert len(tools) == 7
    for tool in tools:
        jsonschema.Draft202012Validator.check_schema(tool.input_schema)
        assert tool.input_schema["type"] == "object"
        assert "token" not in tool.input_schema["properties"]
        assert tool.is_read_only and tool.is_concurrency_safe
        for prop in tool.input_schema["properties"].values():
            assert prop.get("description")


def test_standalone_construction():
    assert DiffbotWebSearch(token=TOKEN).name == "diffbot_web_search"
    assert DiffbotKGQuery(token=TOKEN).name == "diffbot_kg_query"
