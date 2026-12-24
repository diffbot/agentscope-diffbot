from __future__ import annotations

from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase, require_list
from ._format import project_web_result, render_list


class DiffbotWebSearch(DiffbotToolBase):
    name = "diffbot_web_search"
    description = (
        "Search the live web with Diffbot and get ranked results with page URLs, titles, "
        "dates and relevant content snippets. Use this first for current events, facts and "
        "to find pages worth reading; follow up with diffbot_extract for a full page."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "maxLength": 2_000,
                "description": "The web search query.",
            },
            "num_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Number of results to return (default chosen by Diffbot).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        query = args["query"]
        num_results = args.get("num_results")
        raw = await db.web_search(
            query, num_results=None if num_results is None else int(num_results)
        )
        projected = [project_web_result(r) for r in require_list(raw, "search_results")]
        header = f"Diffbot web search for {query!r}: {len(projected)} results"
        text, shown = render_list(header, projected, self._max_output_chars)
        return text, self._metadata({"results": projected[:shown]}, raw)
