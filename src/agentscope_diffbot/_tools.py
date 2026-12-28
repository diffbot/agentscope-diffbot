from __future__ import annotations

from types import TracebackType
from typing import Self

import httpx
from agentscope.tool import ToolBase, ToolGroup
from diffbot import RetryPolicy

from ._base import DiffbotToolBase, check_max_output_chars
from ._client import DEFAULT_TIMEOUT, DiffbotClient
from ._extract import DiffbotExtract
from ._kg_query import DiffbotKGQuery
from ._llm_ask import DiffbotLLMAsk
from ._news_search import DiffbotNewsSearch
from ._organization_search import DiffbotOrganizationSearch
from ._person_search import DiffbotPersonSearch
from ._web_search import DiffbotWebSearch

DEFAULT_TOOL_CLASSES: tuple[type[DiffbotToolBase], ...] = (
    DiffbotWebSearch,
    DiffbotExtract,
    DiffbotOrganizationSearch,
    DiffbotPersonSearch,
    DiffbotNewsSearch,
    DiffbotLLMAsk,
)

_GROUP_DESCRIPTION = (
    "Diffbot: web search, page extraction, Knowledge Graph search for companies, people "
    "and news, and a grounded LLM. Activate for research or fact lookup."
)
_GROUP_INSTRUCTIONS = (
    "Use diffbot_web_search to find pages, then diffbot_extract to read the ones that matter. "
    "Use diffbot_organization_search / diffbot_person_search for firmographics and profiles, "
    "diffbot_news_search for recent coverage, and diffbot_llm_ask for grounded answers. "
    "Cite source URLs in your answer."
)


class DiffbotTools:
    """Factory that builds the Diffbot tools around one shared client."""

    def __init__(
        self,
        token: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        include_kg_query: bool = False,
        max_output_chars: int = DiffbotToolBase.DEFAULT_MAX_OUTPUT_CHARS,
        include_raw: bool = False,
        retry: RetryPolicy | bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # Resolves the token eagerly so a missing token fails at construction.
        self._client = DiffbotClient(token, timeout=timeout, retry=retry, transport=transport)
        self._include_kg_query = include_kg_query
        self._max_output_chars = check_max_output_chars(max_output_chars)
        self._include_raw = include_raw
        self._tools: list[DiffbotToolBase] | None = None

    def tools(self) -> list[DiffbotToolBase]:
        if self._tools is None:
            classes = list(DEFAULT_TOOL_CLASSES)
            if self._include_kg_query:
                classes.append(DiffbotKGQuery)
            self._tools = [
                cls(
                    client=self._client,
                    max_output_chars=self._max_output_chars,
                    include_raw=self._include_raw,
                )
                for cls in classes
            ]
        return list(self._tools)

    def tool_group(
        self,
        name: str = "diffbot",
        *,
        description: str | None = None,
        instructions: str | None = None,
    ) -> ToolGroup:
        if name == "basic":
            raise ValueError(
                "'basic' is reserved; use Toolkit(tools=DiffbotTools(...).tools()) "
                "for always-on tools"
            )
        return ToolGroup(
            name=name,
            description=description or _GROUP_DESCRIPTION,
            instructions=instructions or _GROUP_INSTRUCTIONS,
            tools=list[ToolBase](self.tools()),
        )

    async def close(self) -> None:
        await self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def __repr__(self) -> str:
        return "DiffbotTools(token=***)"
