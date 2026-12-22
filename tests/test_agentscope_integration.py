from __future__ import annotations

import json

import httpx
import pytest
from agentscope.agent import Agent
from agentscope.credential import OpenAICredential
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, ToolResultState, UserMsg
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit, ToolResponse
from pydantic import BaseModel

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


SSE = 'data: {"choices":[{"delta":{"content":"Diffbot is a KG."}}]}\n\ndata: [DONE]\n\n'


def _fake_diffbot(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/api/v1/web_search":
        return httpx.Response(200, json={"search_results": [{"pageUrl": "https://a.com"}]})
    if path.startswith("/v3/"):
        return httpx.Response(200, json={"objects": [{"title": "T", "markdown": "body"}]})
    if path.endswith("/dql"):
        return httpx.Response(200, json={"hits": 1, "data": [{"entity": {"name": "Diffbot"}}]})
    if path.endswith("/chat/completions"):
        return httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})
    return httpx.Response(404, json={"error": "unexpected"})


AGENT_CALLS = [
    ("diffbot_web_search", {"query": "diffbot"}),
    ("diffbot_extract", {"url": "https://a.com"}),
    ("diffbot_organization_search", {"name": "Diffbot"}),
    ("diffbot_person_search", {"employer": "Diffbot"}),
    ("diffbot_news_search", {"mentions": "Diffbot"}),
    ("diffbot_llm_ask", {"question": "What is Diffbot?"}),
]


class _ScriptedModel(ChatModelBase):
    """Emits one tool call per scripted step, then a final text answer."""

    class Parameters(BaseModel):
        pass

    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        super().__init__(
            credential=OpenAICredential(api_key="unused"),
            model="scripted",
            parameters=self.Parameters(),
            stream=False,
            max_retries=0,
        )
        self.formatter = OpenAIChatFormatter()
        self._calls = list(calls)
        self.last_messages: list = []

    async def _call_api(self, model_name, messages, tools=None, tool_choice=None, **kwargs):
        self.last_messages = list(messages)
        if self._calls:
            name, args = self._calls.pop(0)
            block = ToolCallBlock(id=f"call-{len(self._calls)}", name=name, input=json.dumps(args))
            return ChatResponse(content=[block], is_last=True)
        return ChatResponse(content=[TextBlock(text="done")], is_last=True)


async def test_agent_react_loop_runs_every_default_tool():
    """Every default tool runs inside an Agent in DEFAULT mode without a confirmation prompt."""
    seen: list[httpx.Request] = []
    tools = make_tools(_fake_diffbot, seen)
    model = _ScriptedModel(AGENT_CALLS)
    agent = Agent(
        name="researcher",
        system_prompt="Use the Diffbot tools.",
        model=model,
        toolkit=Toolkit(tools=tools.tools()),
    )
    reply = await agent.reply(UserMsg("user", "Research Diffbot."))
    assert reply.get_text_content() == "done"
    assert len(seen) == len(AGENT_CALLS)
    results = [
        block
        for msg in model.last_messages
        for block in (msg.content if isinstance(msg.content, list) else [])
        if getattr(block, "type", None) == "tool_result"
    ]
    assert [r.name for r in results] == [name for name, _ in AGENT_CALLS]
    assert all(r.state == ToolResultState.SUCCESS for r in results)
