"""Live smoke tests: 7 API calls. Run with ``pytest -m live`` and DIFFBOT_API_TOKEN set.

A missing token fails the tests rather than skipping them. The assertions parse what the
model sees and require non-empty results.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from agentscope.message import ToolResultState

from agentscope_diffbot import DiffbotTools

pytestmark = pytest.mark.live


async def _call(name: str, *, include_raw: bool = False, **args: Any) -> tuple[str, dict]:
    async with DiffbotTools(include_raw=include_raw) as diffbot:
        tool = next(t for t in diffbot.tools() if t.name == name)
        chunk = await tool(**args)
    text = "".join(getattr(b, "text", "") for b in chunk.content)
    assert chunk.state == ToolResultState.SUCCESS, text
    return text, chunk.metadata


def _records(text: str) -> list[dict]:
    """The JSON list after the one-line header."""
    records = json.loads(text.split("\n", 1)[1])
    assert records, text
    return records


def _after_url_line(text: str) -> str:
    return text[text.index("\nURL: ") :].split("\n\n", 1)[1].strip()


async def test_live_extract_default():
    text, _ = await _call("diffbot_extract", url="https://www.diffbot.com")
    body = _after_url_line(text)
    assert len(body) >= 200
    assert not body.startswith("{")


async def test_live_extract_article():
    text, _ = await _call(
        "diffbot_extract", url="https://en.wikipedia.org/wiki/Knowledge_graph", page_type="article"
    )
    rest = _after_url_line(text)
    fields, end = json.JSONDecoder().raw_decode(rest)
    assert fields["type"] == "article"
    assert fields["title"]
    assert rest[end:].strip()


async def test_live_web_search():
    text, _ = await _call("diffbot_web_search", query="Diffbot knowledge graph", num_results=3)
    assert any(r.get("url") and r.get("content") for r in _records(text))


async def test_live_organization_search():
    industry = "Software Companies"
    text, metadata = await _call(
        "diffbot_organization_search",
        include_raw=True,
        industry=industry,
        country="United States",
        size=3,
    )
    _records(text)
    for item in metadata["diffbot"]["data"]:
        categories = item.get("entity", item).get("categories") or []
        assert industry in [c.get("name") for c in categories]


async def test_live_person_search():
    employer, title = "Microsoft", "Software Engineer"
    text, _ = await _call("diffbot_person_search", employer=employer, title=title, size=3)
    assert any(
        employer.casefold() in job.get("employer", "").casefold()
        and title.casefold() in job.get("title", "").casefold()
        for person in _records(text)
        for job in person.get("employments", [])
    )


async def test_live_news_search():
    text, _ = await _call("diffbot_news_search", mentions="Microsoft", size=3)
    assert any(r.get("title") and r.get("url") for r in _records(text))


async def test_live_llm_ask():
    text, _ = await _call("diffbot_llm_ask", question="What is Diffbot? Answer in one sentence.")
    assert text.strip()
    assert "<think>" not in text
