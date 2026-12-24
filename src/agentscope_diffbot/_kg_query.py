from __future__ import annotations

from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase
from ._format import identify_entity, project_entity
from ._kg_common import _render


class DiffbotKGQuery(DiffbotToolBase):
    """Raw DQL access. Exported for power users; not in the default tool list."""

    name = "diffbot_kg_query"
    description = (
        "Run a raw Diffbot Query Language (DQL) query against the Diffbot Knowledge Graph, "
        'e.g. `type:Organization categories.name:"Software Companies" nbEmployees>500`. '
        "Prefer the organization, person and news search tools unless you need custom DQL."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "maxLength": 10_000,
                "description": "The DQL query.",
            },
            "size": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 10,
                "description": "Maximum number of results.",
            },
            "from": {
                "type": "integer",
                "minimum": 0,
                "default": 0,
                "description": "Result offset for pagination.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        query = args["query"]
        raw = await db.dql(query, size=int(args.get("size", 10)), from_=int(args.get("from", 0)))
        text, shown, hits = _render(raw, "results", project_entity, self._max_output_chars)
        results = [identify_entity(e) for e in shown]
        return text, self._metadata({"dql": query, "hits": hits, "results": results}, raw)
