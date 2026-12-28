from __future__ import annotations

import asyncio

import diffbot
import httpx
import pytest
from agentscope.tool import ToolGroup

from agentscope_diffbot import (
    DiffbotExtract,
    DiffbotLLMAsk,
    DiffbotNewsSearch,
    DiffbotOrganizationSearch,
    DiffbotPersonSearch,
    DiffbotTools,
    DiffbotWebSearch,
    MissingTokenError,
)
from agentscope_diffbot._client import DiffbotClient

from .conftest import TOKEN, make_tools

DEFAULT_NAMES = {
    "diffbot_web_search",
    "diffbot_extract",
    "diffbot_organization_search",
    "diffbot_person_search",
    "diffbot_news_search",
    "diffbot_llm_ask",
}


def test_env_fallback(monkeypatch):
    monkeypatch.setenv("DIFFBOT_API_TOKEN", "from-env")
    assert DiffbotClient()._token == "from-env"


def test_explicit_beats_env(monkeypatch):
    monkeypatch.setenv("DIFFBOT_API_TOKEN", "from-env")
    assert DiffbotClient("explicit")._token == "explicit"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_token(value, monkeypatch):
    with pytest.raises(MissingTokenError):
        DiffbotTools(token=value)
    monkeypatch.setenv("DIFFBOT_API_TOKEN", "  ")
    with pytest.raises(MissingTokenError):
        DiffbotWebSearch(token=value)


def test_resolve_token_never_called(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("resolve_token must not be used")

    monkeypatch.setattr(diffbot, "resolve_token", boom, raising=False)
    DiffbotTools(token=TOKEN).tools()


def test_default_tool_names():
    names = [t.name for t in DiffbotTools(token=TOKEN).tools()]
    assert set(names) == DEFAULT_NAMES
    assert len(names) == 6
    assert all(n.startswith("diffbot_") for n in names)
    with_kg = [t.name for t in DiffbotTools(token=TOKEN, include_kg_query=True).tools()]
    assert set(with_kg) == DEFAULT_NAMES | {"diffbot_kg_query"}


async def test_shared_client_and_lifecycle():
    tools = make_tools(lambda r: httpx.Response(200, json={"search_results": []}))
    a, b = tools.tools()[0], tools.tools()[1]
    assert a._client is b._client
    first = await a._client.get()
    assert await b._client.get() is first
    await tools.close()
    assert not a._client._clients
    second = await a._client.get()
    assert second is not first
    async with tools:
        pass
    assert not a._client._clients


def test_each_event_loop_gets_its_own_client():
    client = DiffbotClient(TOKEN)
    loop_a, loop_b = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        a = loop_a.run_until_complete(client.get())
        b = loop_b.run_until_complete(client.get())
        assert a is not b
        # Going back to the first loop reuses its client instead of replacing it.
        assert loop_a.run_until_complete(client.get()) is a
        loop_b.run_until_complete(client.close())
        assert b._http.is_closed and not a._http.is_closed
        loop_a.run_until_complete(client.close())
        assert a._http.is_closed
    finally:
        loop_a.close()
        loop_b.close()


def test_clients_of_closed_loops_are_dropped():
    client = DiffbotClient(TOKEN)
    old = asyncio.new_event_loop()
    old.run_until_complete(client.get())
    old.close()
    new = asyncio.new_event_loop()
    try:
        new.run_until_complete(client.get())
        assert list(client._clients) == [new]
    finally:
        new.run_until_complete(client.close())
        new.close()


@pytest.mark.parametrize("value", [0, -5])
def test_max_output_chars_must_be_positive(value):
    with pytest.raises(ValueError, match="max_output_chars"):
        DiffbotTools(token=TOKEN, max_output_chars=value)
    with pytest.raises(ValueError, match="max_output_chars"):
        DiffbotWebSearch(token=TOKEN, max_output_chars=value)


def test_tool_group():
    dt = DiffbotTools(token=TOKEN)
    group = dt.tool_group()
    assert isinstance(group, ToolGroup)
    assert group.name == "diffbot"
    assert {t.name for t in group.tools} == DEFAULT_NAMES
    with pytest.raises(ValueError, match="basic"):
        dt.tool_group("basic")


def test_repr_hides_token():
    dt = DiffbotTools(token=TOKEN)
    for obj in [dt, dt._client, *dt.tools()]:
        assert TOKEN not in repr(obj)


def test_standalone_classes():
    for cls in (
        DiffbotWebSearch, DiffbotExtract, DiffbotOrganizationSearch,
        DiffbotPersonSearch, DiffbotNewsSearch, DiffbotLLMAsk,
    ):  # fmt: skip
        assert cls(token=TOKEN).name in DEFAULT_NAMES
