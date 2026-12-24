from __future__ import annotations

from typing import Any

from ._dql import OWNERSHIP, build_organization_query
from ._format import project_organization
from ._kg_common import SIZE_PROPERTY, DQLSearchTool, int_prop, str_prop


class DiffbotOrganizationSearch(DQLSearchTool):
    name = "diffbot_organization_search"
    description = (
        "Find companies and organizations in the Diffbot Knowledge Graph by name, website, "
        "industry, location, size, revenue or public/private status. Returns firmographics "
        "(industry, employees, revenue, location, homepage). At least one filter is required."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "name": str_prop("Organization name."),
            "homepage": str_prop("Website or domain, e.g. 'diffbot.com'."),
            "industry": str_prop("Industry, e.g. 'Software Companies'."),
            "city": str_prop("Headquarters city."),
            "country": str_prop("Headquarters country, e.g. 'United States'."),
            "min_employees": int_prop("Minimum number of employees."),
            "max_employees": int_prop("Maximum number of employees."),
            "min_revenue_usd": int_prop("Minimum annual revenue in USD."),
            "max_revenue_usd": int_prop("Maximum annual revenue in USD."),
            "ownership": {
                "type": "string",
                "enum": list(OWNERSHIP),
                "description": "Only publicly traded or only private companies.",
            },
            "size": SIZE_PROPERTY,
        },
        "additionalProperties": False,
    }
    noun = "organizations"
    _builder_args = (
        "name", "homepage", "industry", "city", "country", "min_employees",
        "max_employees", "min_revenue_usd", "max_revenue_usd", "ownership",
    )  # fmt: skip

    def _build(self, **filters: Any) -> str:
        return build_organization_query(**filters)

    def _project(self, entity: Any, args: dict[str, Any]) -> Any:
        return project_organization(entity)
