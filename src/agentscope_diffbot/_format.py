"""Output shaping: truncation and compact, defensive projections of API results."""

from __future__ import annotations

import json
from typing import Any

TRUNCATED_SUFFIX = "\n…[truncated]"


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + TRUNCATED_SUFFIX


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


def _date_str(value: Any) -> Any:
    return _d(value).get("str") if isinstance(value, dict) else value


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
    industries = e.get("industries")
    return _compact(
        {
            "name": e.get("name"),
            "homepage": e.get("homepageUri"),
            "description": trim(e.get("description") or e.get("summary"), 500),
            "industries": industries[:5] if isinstance(industries, list) else None,
            "city": _get(e, "location", "city", "name"),
            "country": _get(e, "location", "country", "name"),
            "employees": e.get("nbEmployees"),
            "revenue_usd": _get(e, "revenue", "value"),
            "is_public": e.get("isPublic"),
            "founded": _date_str(e.get("foundingDate")),
            "diffbot_uri": e.get("diffbotUri"),
        }
    )


def project_person(e: Any) -> dict[str, Any]:
    e = _d(e)
    employments = e.get("employments")
    jobs = []
    if isinstance(employments, list):
        for job in employments[:3]:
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
