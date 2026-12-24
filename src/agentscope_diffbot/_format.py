"""Output shaping: truncation and compact, defensive projections of API results."""

from __future__ import annotations

import json
import re
from typing import Any

TRUNCATED_SUFFIX = "\n…[truncated]"


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + TRUNCATED_SUFFIX


def render_list(header: str, records: list[Any], limit: int, note: str = "") -> tuple[str, int]:
    """A one-line header plus the JSON of as many whole records as fit in ``limit``.

    Returns the text and the number of records shown. At least one record is always
    included; if that one alone is too long, the caller's :func:`truncate` cuts it.
    """
    full = f"{header}.{note}\n{to_json(records)}"
    if len(full) <= limit or not records:
        return full, len(records)

    def partial(n: int) -> str:
        return f"{header}; showing the first {n}.{note}\n{to_json(records[:n])}"

    shown = 1
    while shown + 1 < len(records) and len(partial(shown + 1)) <= limit:
        shown += 1
    return partial(shown), shown


def trim(value: Any, n: int) -> Any:
    if isinstance(value, str) and len(value) > n:
        return value[:n] + "…"
    return value


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _d(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _get(obj: Any, *path: str) -> Any:
    for key in path:
        obj = _d(obj).get(key)
    return obj


def _compact(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


_DQL_DATE = re.compile(r"^d(?=\d{4}-)")


def _date_str(value: Any) -> Any:
    value = _d(value).get("str") if isinstance(value, dict) else value
    # Knowledge Graph dates look like "d2026-12-01T10:00".
    return _DQL_DATE.sub("", value) if isinstance(value, str) else value


def _industries(e: dict[str, Any]) -> list[Any] | None:
    categories = e.get("categories")
    if isinstance(categories, list):
        names = [_d(c).get("name") for c in categories]
        names = [n for n in names if n]
        if names:
            return names[:5]
    industries = e.get("industries")
    return industries[:5] if isinstance(industries, list) else None


def project_web_result(r: Any) -> dict[str, Any]:
    r = _d(r)
    return _compact(
        {
            "title": r.get("title"),
            "url": r.get("pageUrl"),
            "date": r.get("date"),
            "content": trim(r.get("content"), 1000),
        }
    )


def project_organization(e: Any) -> dict[str, Any]:
    e = _d(e)
    return _compact(
        {
            "name": e.get("name"),
            "homepage": e.get("homepageUri"),
            "description": trim(e.get("description") or e.get("summary"), 500),
            "industries": _industries(e),
            "city": _get(e, "location", "city", "name"),
            "country": _get(e, "location", "country", "name"),
            "employees": e.get("nbEmployees"),
            "revenue_usd": _get(e, "revenue", "value"),
            "is_public": e.get("isPublic"),
            "founded": _date_str(e.get("foundingDate")),
            "diffbot_uri": e.get("diffbotUri"),
        }
    )


def _job_matches(job: Any, employer: str | None, title: str | None) -> int:
    """How many of the searched-for employer and title this job matches."""
    matches = 0
    for wanted, actual in (
        (employer, _get(job, "employer", "name")),
        (title, _d(job).get("title")),
    ):
        needle = (wanted or "").strip().casefold()
        if needle and isinstance(actual, str) and needle in actual.casefold():
            matches += 1
    return matches


def project_person(
    e: Any, *, employer: str | None = None, title: str | None = None
) -> dict[str, Any]:
    e = _d(e)
    employments = e.get("employments")
    jobs = []
    if isinstance(employments, list):
        # Stable sort: matching jobs first, otherwise the original order.
        ranked = sorted(employments, key=lambda j: -_job_matches(j, employer, title))
        for job in ranked[:3]:
            job = _d(job)
            jobs.append(
                _compact(
                    {
                        "title": job.get("title"),
                        "employer": _get(job, "employer", "name"),
                        "current": job.get("isCurrent"),
                    }
                )
            )
    return _compact(
        {
            "name": e.get("name"),
            "summary": trim(e.get("summary") or e.get("description"), 300),
            "employments": jobs,
            "city": _get(e, "location", "city", "name"),
            "country": _get(e, "location", "country", "name"),
            "linkedin": e.get("linkedInUri"),
            "diffbot_uri": e.get("diffbotUri"),
        }
    )


def project_article(e: Any) -> dict[str, Any]:
    e = _d(e)
    return _compact(
        {
            "title": e.get("title"),
            "url": e.get("pageUrl"),
            "site": e.get("siteName"),
            "date": _date_str(e.get("date")),
            "author": e.get("author"),
            "language": e.get("language"),
            "summary": trim(e.get("summary") or e.get("text"), 500),
        }
    )


def project_entity(e: Any) -> Any:
    """KG Query returns arbitrary entity types, so the entity is kept whole."""
    return e


def identify_entity(e: Any) -> dict[str, Any]:
    """Identifying fields only, so that contact details stay out of result metadata."""
    e = _d(e)
    return _compact({k: e.get(k) for k in ("name", "title", "type", "diffbotUri", "pageUrl")})
