from __future__ import annotations

from typing import Any

from ._dql import build_person_query
from ._format import project_person
from ._kg_common import SIZE_PROPERTY, DQLSearchTool, str_prop


class DiffbotPersonSearch(DQLSearchTool):
    name = "diffbot_person_search"
    description = (
        "Find people in the Diffbot Knowledge Graph by name, employer, job title or location. "
        "Returns professional profiles (current and past roles, location, profile links). "
        "At least one filter is required."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "name": str_prop("Person's full name."),
            "employer": str_prop("Current or past employer name."),
            "title": str_prop("Job title, e.g. 'Chief Technology Officer'."),
            "city": str_prop("City of residence."),
            "country": str_prop("Country of residence."),
            "size": SIZE_PROPERTY,
        },
        "additionalProperties": False,
    }
    noun = "people"
    _builder_args = ("name", "employer", "title", "city", "country")

    def _build(self, **filters: Any) -> str:
        return build_person_query(**filters)

    def _project(self, entity: Any, args: dict[str, Any]) -> Any:
        return project_person(entity, employer=args.get("employer"), title=args.get("title"))
