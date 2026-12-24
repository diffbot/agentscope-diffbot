"""Shared plumbing for DQL-backed search tools."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase, require_list
from ._format import render_list, trim

SIZE_PROPERTY = {
    "type": "integer",
    "minimum": 1,
    "maximum": 25,
    "default": 10,
    "description": "Maximum number of results to return.",
}


def str_prop(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


def int_prop(description: str) -> dict[str, Any]:
    return {"type": "integer", "minimum": 0, "description": description}


class DQLSearchTool(DiffbotToolBase):
    """Builds a DQL query from structured args, runs it and projects the entities."""

    noun = "results"
    _builder_args: tuple[str, ...] = ()

    def _build(self, **filters: Any) -> str:
        raise NotImplementedError

    def _project(self, entity: Any, args: dict[str, Any]) -> Any:
        raise NotImplementedError

    async def _query(self, db: DiffbotAsync, query: str, size: int, args: dict[str, Any]) -> Any:
        return await db.dql(query, size=size)

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        query = self._build(**{k: args.get(k) for k in self._builder_args})
        raw = await self._query(db, query, int(args.get("size", 10)), args)
        text, shown, hits = _render(
            raw, self.noun, lambda e: self._project(e, args), self._max_output_chars
        )
        return text, self._metadata({"dql": query, "hits": hits, "results": shown}, raw)


def _rewrite_note(raw: dict[str, Any]) -> str:
    """Diffbot reports changes it made to a query, such as an added date limit."""
    rewrites = raw.get("rewrites")
    if not isinstance(rewrites, list):
        return ""
    reasons = [r.get("reason") for r in rewrites if isinstance(r, dict)]
    cleaned = [trim(" ".join(r.split()), 300) for r in reasons if isinstance(r, str)]
    return f" Diffbot rewrote the query: {'; '.join(cleaned)}" if cleaned else ""


def _render(
    raw: Any, noun: str, project: Callable[[Any], Any], limit: int
) -> tuple[str, list[Any], Any]:
    """Return the text for the model, the records shown in it and the total hit count."""
    data = require_list(raw, "data")
    entities = [
        project(item.get("entity", item) if isinstance(item, dict) else item) for item in data
    ]
    hits = raw.get("hits")
    total = hits if hits is not None else "unknown"
    header = f"Found {len(entities)} {noun} ({total} total matches)"
    text, shown = render_list(header, entities, limit, _rewrite_note(raw))
    return text, entities[:shown], hits
