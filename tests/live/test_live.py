"""Live smoke tests; run with ``pytest -m live`` and DIFFBOT_API_TOKEN set."""

from __future__ import annotations

import os

import pytest
from agentscope.message import ToolResultState

from agentscope_diffbot import DiffbotTools

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("DIFFBOT_API_TOKEN"), reason="DIFFBOT_API_TOKEN not set"),
]

CALLS = [
    ("diffbot_web_search", {"query": "Diffbot knowledge graph", "num_results": 3}),
    ("diffbot_extract", {"url": "https://www.diffbot.com"}),
    ("diffbot_organization_search", {"name": "Diffbot", "size": 1}),
    ("diffbot_person_search", {"employer": "Diffbot", "size": 1}),
    ("diffbot_news_search", {"mentions": "Diffbot", "size": 1}),
    ("diffbot_llm_ask", {"question": "What is Diffbot? Answer in one sentence."}),
]


@pytest.mark.parametrize(("name", "args"), CALLS, ids=[c[0] for c in CALLS])
async def test_live(name, args):
    async with DiffbotTools() as diffbot:
        tool = next(t for t in diffbot.tools() if t.name == name)
        chunk = await tool(**args)
    assert chunk.state == ToolResultState.SUCCESS
    assert "".join(getattr(b, "text", "") for b in chunk.content).strip()
