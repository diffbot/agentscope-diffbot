from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from diffbot import DiffbotAsync

from ._dql import _iso_date, build_news_query
from ._format import project_article
from ._kg_common import SIZE_PROPERTY, DQLSearchTool, str_prop

# By default a date-sorted article query only searches about the last 6 months, so older
# date filters need ``searchArchive``. The margin keeps clear of that boundary.
ARCHIVE_AFTER_DAYS = 150


def _today() -> date:
    return datetime.now(UTC).date()


def _needs_archive(args: dict[str, Any]) -> bool:
    today = _today()
    for key in ("since", "until"):
        value = (args.get(key) or "").strip()
        if value:
            day = date.fromisoformat(_iso_date(value, field=key))
            if (today - day).days > ARCHIVE_AFTER_DAYS:
                return True
    return False


class DiffbotNewsSearch(DQLSearchTool):
    name = "diffbot_news_search"
    description = (
        "Search news and articles in the Diffbot Knowledge Graph by mentioned entity, text, "
        "title, publisher, language and date range. Returns articles newest first with title, "
        "URL, publisher, date and a summary. At least one of mentions, text, title or publisher "
        "is required. Without a since or until older than 150 days, only about the last 6 "
        "months are searched."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "mentions": str_prop("Company, person or topic the article mentions."),
            "text": str_prop("Phrase that must appear in the article text."),
            "title": str_prop("Phrase that must appear in the title."),
            "publisher": str_prop("Publisher / site name, e.g. 'Reuters'."),
            "language": str_prop(
                "Two-letter lowercase language code, e.g. 'en'.", pattern="^[a-z]{2}$"
            ),
            "since": str_prop("Earliest publication date, ISO-8601 (YYYY-MM-DD)."),
            "until": str_prop("Latest publication date, ISO-8601 (YYYY-MM-DD)."),
            "size": SIZE_PROPERTY,
        },
        "additionalProperties": False,
    }
    noun = "articles"
    _builder_args = ("mentions", "text", "title", "publisher", "language", "since", "until")

    def _build(self, **filters: Any) -> str:
        return build_news_query(**filters)

    async def _query(self, db: DiffbotAsync, query: str, size: int, args: dict[str, Any]) -> Any:
        if not _needs_archive(args):
            return await db.dql(query, size=size)
        # The docs define searchArchive as a query parameter; db.dql() can only extend the body.
        response = await db.request(
            "POST",
            db.dql_url,
            params={"token": db.token, "searchArchive": 1},
            json={"query": query, "size": size},
        )
        return response.json()

    def _project(self, entity: Any, args: dict[str, Any]) -> Any:
        return project_article(entity)
