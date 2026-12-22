from __future__ import annotations

from typing import Any

from ._dql import build_news_query
from ._format import project_article
from ._kg_common import SIZE_PROPERTY, DQLSearchTool, str_prop


class DiffbotNewsSearch(DQLSearchTool):
    name = "diffbot_news_search"
    description = (
        "Search news and articles in the Diffbot Knowledge Graph by mentioned entity, text, "
        "title, publisher, language and date range. Returns articles newest first with title, "
        "URL, publisher, date and a summary. At least one filter is required."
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

    def _project(self, entity: Any) -> Any:
        return project_article(entity)
