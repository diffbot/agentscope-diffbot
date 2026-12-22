"""Shared plumbing for DQL-backed search tools."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase
from ._format import to_json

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

    def _project(self, entity: Any) -> Any:
        raise NotImplementedError

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        query = self._build(**{k: args.get(k) for k in self._builder_args})
        raw = await db.dql(query, size=args.get("size", 10))
        return _render(raw, query, self.noun, self._project)


def _render(
    raw: Any, query: str, noun: str, project: Callable[[Any], Any]
) -> tuple[str, dict[str, Any]]:
    data = raw.get("data") if isinstance(raw, dict) else None
    data = data if isinstance(data, list) else []
    entities = [
        project(item.get("entity", item) if isinstance(item, dict) else item) for item in data
    ]
    hits = raw.get("hits") if isinstance(raw, dict) else None
    total = hits if hits is not None else "unknown"
    text = f"Found {len(entities)} {noun} ({total} total matches).\n{to_json(entities)}"
    return text, {"dql": query, "diffbot": raw}
