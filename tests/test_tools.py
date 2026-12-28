from __future__ import annotations

import json
from datetime import date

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
    assert chunk.metadata["results"][0]["url"] == "https://diffbot.com"
    assert "diffbot" not in chunk.metadata


async def test_extract_analyze_markdown(requests_seen):
    payload = {
        "objects": [
            {"type": "article", "title": "Hi", "pageUrl": "https://a.com/x", "content": "# Body"}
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
    assert "{" not in text  # the body, not a JSON dump of the object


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
    assert chunk.metadata["hits"] == 42
    assert len(chunk.metadata["results"]) == 1
    assert "diffbot" not in chunk.metadata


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
        ("diffbot_extract", {"url": 5}),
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


def _payload_of(chunk):
    """The JSON after the one-line header, as the model sees it."""
    return json.loads(text_of(chunk).split("\n", 1)[1])


async def _extract(obj_or_objects, page_type="article", **kw):
    objects = obj_or_objects if isinstance(obj_or_objects, list) else [obj_or_objects]
    tools = make_tools(_json({"objects": objects}), **kw)
    return await tool_named(tools, "diffbot_extract")(url="https://a.com", page_type=page_type)


async def test_extract_long_article_keeps_fields_and_prints_body_once():
    body = " ".join(f"w{i}" for i in range(4000))  # over the 20,000-character cap
    obj = {"type": "article", "title": "T", "text": body, "author": "Ada", "siteName": "Site"}
    text = text_of(await _extract(obj))
    assert "Ada" in text and "Site" in text
    assert text.count(body[:200]) == 1
    assert text.index('"author"') < text.index(body[:200])


@pytest.mark.parametrize("page_type", ["analyze", "product"])
async def test_extract_never_returns_html(page_type):
    obj = {"title": "P", "html": "<p>raw</p>", "posts": [{"text": "hey", "html": "<b>x</b>"}]}
    text = text_of(await _extract(obj, page_type))
    assert "<p>" not in text and "<b>" not in text
    assert text.count('"hey"') == 1


async def test_extract_shows_or_counts_other_objects():
    objects = [{"title": "One", "text": "first"}, {"title": "Two", "text": "second " * 40}]
    text = text_of(await _extract(objects))
    assert "first" in text and "second" in text
    text = text_of(await _extract(objects, max_output_chars=200))
    assert "first" in text and "second" not in text
    assert "1 left out" in text


@pytest.fixture
def fixed_today(monkeypatch):
    monkeypatch.setattr("agentscope_diffbot._news_search._today", lambda: date(2026, 12, 24))


@pytest.mark.parametrize(
    ("dates", "archive"),
    [
        ({}, False),
        ({"since": "2026-12-01"}, False),
        ({"since": "2026-12-01", "until": "2026-12-20"}, False),
        ({"since": "2024-01-01"}, True),
        ({"until": "2024-02-01"}, True),
        ({"since": "2026-07-27"}, False),  # exactly 150 days
        ({"since": "2026-07-26"}, True),
    ],
)
async def test_news_archive_for_old_dates(fixed_today, requests_seen, dates, archive):
    tools = make_tools(_json(DQL_PAYLOAD), requests_seen)
    chunk = await tool_named(tools, "diffbot_news_search")(mentions="X", size=3.0, **dates)
    assert chunk.state == ToolResultState.SUCCESS
    req = requests_seen[0]
    assert req.method == "POST" and req.url.path == "/kg/v3/dql"
    assert req.url.params["token"] == TOKEN
    assert req.url.params.get("searchArchive") == ("1" if archive else None)
    assert json.loads(req.content)["size"] == 3


async def test_rewrite_reasons_are_in_the_header():
    payload = {"hits": 0, "data": [], "rewrites": [{"reason": "Added a date\nlimit."}]}
    tools = make_tools(_json(payload))
    chunk = await tool_named(tools, "diffbot_news_search")(mentions="X")
    assert "Added a date limit." in text_of(chunk).split("\n")[0]
    assert _payload_of(chunk) == []


async def test_categories_fill_industries_and_dates_lose_the_dql_prefix():
    org = {"name": "O", "categories": [{"name": "Software Companies"}], "industries": ["Old"]}
    tools = make_tools(_json({"data": [{"entity": org}]}))
    chunk = await tool_named(tools, "diffbot_organization_search")(name="O")
    assert _payload_of(chunk)[0]["industries"] == ["Software Companies"]
    article = {"title": "A", "date": {"str": "d2026-12-01T10:00"}}
    tools = make_tools(_json({"data": [{"entity": article}]}))
    chunk = await tool_named(tools, "diffbot_news_search")(mentions="X")
    assert _payload_of(chunk)[0]["date"] == "2026-12-01T10:00"


async def test_matching_jobs_are_listed_first():
    jobs = [{"title": f"Job {i}", "employer": {"name": "Other"}} for i in range(3)]
    jobs.append({"title": "Chief CEO", "employer": {"name": "Acme Inc"}})
    tools = make_tools(_json({"data": [{"entity": {"employments": jobs}}]}))
    chunk = await tool_named(tools, "diffbot_person_search")(employer="acme", title="ceo")
    first = _payload_of(chunk)[0]["employments"][0]
    assert first == {"title": "Chief CEO", "employer": "Acme Inc"}


@pytest.mark.parametrize(
    ("tool", "args", "payload", "count"),
    [
        (
            "diffbot_web_search",
            {"query": "q"},
            {"search_results": [{"title": "t", "content": "x" * 900}] * 20},
            20,
        ),
        (
            "diffbot_kg_query",
            {"query": "type:Person"},
            {"hits": 50, "data": [{"entity": {"name": "n" * 500}}] * 50},
            50,
        ),
    ],
)
async def test_truncated_lists_stay_valid_json(tool, args, payload, count):
    tools = make_tools(_json(payload), include_kg_query=True, max_output_chars=5000)
    chunk = await tool_named(tools, tool)(**args)
    shown = len(_payload_of(chunk))
    assert 0 < shown < count
    assert f"showing the first {shown}." in text_of(chunk).split("\n")[0]
    assert len(text_of(chunk)) <= 5000
    assert len(chunk.metadata["results"]) == shown


@pytest.mark.parametrize(
    "url",
    [
        "https://",
        "https://exa mple.org/",
        "https://a.com/\nx",
        " https://a.com",
        "https://u:p@a.com/",
        "https://@a.com/",
        "https://a.com:notaport/",
        "https://[::1",
        "ftp://a.com",
        "a.com",
        "http://localhost/",
        "http://LocalHost./",
        "http://api.localhost/",
        "http://127.0.0.1/",
        "http://127.1/",
        "http://2130706433/",
        "http://10.0.0.5/",
        "http://169.254.169.254/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "https://a.com/" + "x" * 2048,
    ],
)
async def test_extract_rejects_bad_urls_without_a_request(requests_seen, url):
    tools = make_tools(_json({"objects": [{"text": "b"}]}), requests_seen)
    chunk = await tool_named(tools, "diffbot_extract")(url=url)
    assert chunk.state == ToolResultState.ERROR
    assert "url" in text_of(chunk)
    assert requests_seen == []


@pytest.mark.parametrize(
    ("url", "sent"),
    [
        ("HTTPS://a.com", "https://a.com"),
        ("http://93.184.216.34/p?q=1", "http://93.184.216.34/p?q=1"),
        ("https://a.com:8443/x", "https://a.com:8443/x"),
    ],
)
async def test_extract_accepts_public_urls(requests_seen, url, sent):
    tools = make_tools(_json({"objects": [{"text": "b"}]}), requests_seen)
    chunk = await tool_named(tools, "diffbot_extract")(url=url)
    assert chunk.state == ToolResultState.SUCCESS
    assert requests_seen[0].url.params["url"] == sent


CONTACT = "ada@example.com"
PERSON = {
    "name": "Ada",
    "type": "Person",
    "emailAddresses": [{"address": CONTACT}],
    "phoneNumbers": [{"string": "+1 555 0100"}],
}


@pytest.mark.parametrize(
    ("tool", "args", "payload"),
    [
        ("diffbot_person_search", {"name": "Ada"}, {"hits": 1, "data": [{"entity": PERSON}]}),
        ("diffbot_kg_query", {"query": "type:Person"}, {"hits": 1, "data": [{"entity": PERSON}]}),
        ("diffbot_web_search", {"query": "q"}, {"search_results": [{"email": CONTACT}]}),
        (
            "diffbot_extract",
            {"url": "https://a.com"},
            {"objects": [{"content": "b", "email": CONTACT}]},
        ),
    ],
)
async def test_raw_response_is_opt_in(tool, args, payload):
    tools = make_tools(_json(payload), include_kg_query=True)
    chunk = await tool_named(tools, tool)(**args)
    assert chunk.state == ToolResultState.SUCCESS
    assert "diffbot" not in chunk.metadata
    assert CONTACT not in json.dumps(chunk.metadata)
    assert "555 0100" not in json.dumps(chunk.metadata)
    tools = make_tools(_json(payload), include_kg_query=True, include_raw=True)
    chunk = await tool_named(tools, tool)(**args)
    assert chunk.metadata["diffbot"] == payload
