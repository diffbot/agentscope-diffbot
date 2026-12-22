from __future__ import annotations

from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase
from ._format import project_web_result, to_json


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
        raw = await db.web_search(query, num_results=args.get("num_results"))
        results = raw.get("search_results") if isinstance(raw, dict) else None
        results = results if isinstance(results, list) else []
        projected = [project_web_result(r) for r in results]
        text = f"Diffbot web search for {query!r}: {len(projected)} results\n{to_json(projected)}"
        return text, {"diffbot": raw}
