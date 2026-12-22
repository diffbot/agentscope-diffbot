from __future__ import annotations

import httpx
import pytest
from agentscope.message import TextBlock, ToolCallBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit, ToolResponse

from agentscope_diffbot import DiffbotTools

from .conftest import TOKEN, make_tools


def _schema_names(schemas):
    return {s["function"]["name"] for s in schemas}


async def test_toolkit_lists_tools():
    schemas = await Toolkit(tools=DiffbotTools(token=TOKEN).tools()).get_tool_schemas()
    assert len(_schema_names(schemas)) == 6
    kg = DiffbotTools(token=TOKEN, include_kg_query=True).tools()
    assert len(_schema_names(await Toolkit(tools=kg).get_tool_schemas())) == 7


async def test_tool_group_is_not_basic():
    dt = DiffbotTools(token=TOKEN)
    toolkit = Toolkit(tool_groups=[dt.tool_group()])
    basic = _schema_names(await toolkit.get_tool_schemas())
    assert not any(n.startswith("diffbot_") for n in basic)
    grouped = _schema_names(await toolkit.get_tool_schemas(groups=["diffbot"]))
    assert {t.name for t in dt.tools()} <= grouped


@pytest.mark.parametrize("index", range(7))
async def test_read_only_and_allowed(index):
    tool = DiffbotTools(token=TOKEN, include_kg_query=True).tools()[index]
    assert await tool.check_read_only({}) is True
    decision = await tool.check_permissions({}, PermissionContext())
    assert decision.behavior is PermissionBehavior.ALLOW
    engine = PermissionEngine(PermissionContext())
    result = await engine.check_permission(tool, {"query": "x"})
    assert result.behavior is PermissionBehavior.ALLOW


async def test_ask_rule_still_applies():
    tool = DiffbotTools(token=TOKEN).tools()[0]
    engine = PermissionEngine(PermissionContext())
    engine.add_rule(
        PermissionRule(
            tool_name=tool.name,
            rule_content=None,
            behavior=PermissionBehavior.ASK,
            source="userSettings",
        )
    )
    result = await engine.check_permission(tool, {"query": "x"})
    assert result.behavior is PermissionBehavior.ASK


async def test_call_tool_end_to_end():
    payload = {"search_results": [{"title": "T", "pageUrl": "https://d.com", "content": "c"}]}
    tools = make_tools(lambda r: httpx.Response(200, json=payload))
    toolkit = Toolkit(tools=tools.tools())
    call = ToolCallBlock(id="c1", name="diffbot_web_search", input='{"query":"diffbot"}')
    items = [item async for item in toolkit.call_tool(call, AgentState())]
    final = items[-1]
    assert isinstance(final, ToolResponse)
    assert final.state == ToolResultState.SUCCESS
    texts = [b.text for b in final.content if isinstance(b, TextBlock)]
    assert any("https://d.com" in t for t in texts)
