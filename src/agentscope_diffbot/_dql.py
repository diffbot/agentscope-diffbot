"""Injection-safe builders that turn structured filters into DQL queries.

Field mapping (confirm against the n8n v0.1 source / the Diffbot ontology if they disagree):

=========================  =====================================================
Input                      DQL clause
=========================  =====================================================
organization (always)      ``type:Organization``
name                       ``name:"..."``
homepage                   ``homepageUri:"..."`` (scheme, ``www.`` and trailing
                           path, query and fragment removed)
industry                   ``categories.name:"..."``
city / country             ``location.city.name:"..."`` /
                           ``location.country.name:"..."``
min/max_employees          ``nbEmployees>=N`` / ``nbEmployees<=N``
min/max_revenue_usd        ``revenue.value>=N`` / ``revenue.value<=N``
ownership                  ``isPublic:true`` / ``isPublic:false``
person (always)            ``type:Person``
employer / title           ``employments.employer.name:"..."`` /
                           ``employments.title:"..."``
employer and title         ``employments.{employer.name:"..." title:"..."}``
                           (both must match the same job)
news (always)              ``type:Article``
mentions / text / title    ``tags.label:"..."`` / ``text:"..."`` / ``title:"..."``
publisher                  ``siteName:"..."``
language                   ``language:"xx"`` (two lowercase letters)
since / until              ``date>="YYYY-MM-DD"`` / ``date<="YYYY-MM-DD"``
news (always, last)        ``sortBy:date``
news (required)            at least one of mentions, text, title or publisher
=========================  =====================================================

Free-text values are always emitted as quoted string literals with ``\\`` and ``"``
escaped; they are never concatenated as raw clauses.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any


class DQLBuildError(ValueError):
    """Raised when a search filter is invalid."""


MAX_VALUE_LEN = 200
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
OWNERSHIP = ("public", "private")
LANGUAGE_RE = re.compile(r"^[a-z]{2}$")


def quote(value: str, *, field: str) -> str:
    """Return ``value`` as a safely quoted DQL string literal."""
    if not isinstance(value, str):
        raise DQLBuildError(f"{field} must be a string")
    value = value.strip()
    if _CONTROL.search(value):
        raise DQLBuildError(f"{field} must be a single line")
    if len(value) > MAX_VALUE_LEN:
        raise DQLBuildError(f"{field} must be at most {MAX_VALUE_LEN} characters")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DQLBuildError("filter values must be strings")
    value = value.strip()
    return value or None


def _text(clauses: list[str], dql_field: str, value: Any, *, field: str) -> None:
    cleaned = _clean(value)
    if cleaned is not None:
        clauses.append(f"{dql_field}:{quote(cleaned, field=field)}")


def _check_int(value: Any, *, field: str) -> int:
    # JSON Schema "integer" accepts whole floats such as 10.0, so accept them here too.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DQLBuildError(f"{field} must be a non-negative integer")
    return value


def _int_range(dql_field: str, lo: Any, hi: Any, *, lo_name: str, hi_name: str) -> list[str]:
    clauses: list[str] = []
    if lo is not None:
        lo = _check_int(lo, field=lo_name)
        clauses.append(f"{dql_field}>={lo}")
    if hi is not None:
        hi = _check_int(hi, field=hi_name)
        clauses.append(f"{dql_field}<={hi}")
    if lo is not None and hi is not None and lo > hi:
        raise DQLBuildError(f"{lo_name} must not be greater than {hi_name}")
    return clauses


def _iso_date(value: str, *, field: str) -> str:
    value = value.strip()
    try:
        if len(value) == 10:
            return date.fromisoformat(value).isoformat()
        if value.endswith(("Z", "z")):
            value = value[:-1] + "+00:00"
        return datetime.fromisoformat(value).date().isoformat()
    except ValueError:
        raise DQLBuildError(f"{field} must be an ISO-8601 date (YYYY-MM-DD)") from None


def _normalise_homepage(value: str) -> str:
    value = re.sub(r"^https?://", "", value.strip(), flags=re.IGNORECASE)
    host = re.split(r"[/?#]", value, maxsplit=1)[0]
    return re.sub(r"^www\.", "", host, flags=re.IGNORECASE)


def _finish(clauses: list[str], filters: int) -> str:
    if filters == 0:
        raise DQLBuildError("Provide at least one search filter.")
    return " ".join(clauses)


def build_organization_query(
    *,
    name: str | None = None,
    homepage: str | None = None,
    industry: str | None = None,
    city: str | None = None,
    country: str | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    min_revenue_usd: int | None = None,
    max_revenue_usd: int | None = None,
    ownership: str | None = None,
) -> str:
    clauses = ["type:Organization"]
    _text(clauses, "name", name, field="name")
    hp = _clean(homepage)
    if hp is not None:
        hp = _normalise_homepage(hp)
        if not hp:
            # Dropping the filter would silently widen the search.
            raise DQLBuildError("homepage must contain a domain, e.g. 'diffbot.com'")
        clauses.append(f"homepageUri:{quote(hp, field='homepage')}")
    _text(clauses, "categories.name", industry, field="industry")
    _text(clauses, "location.city.name", city, field="city")
    _text(clauses, "location.country.name", country, field="country")
    clauses += _int_range(
        "nbEmployees", min_employees, max_employees,
        lo_name="min_employees", hi_name="max_employees",
    )  # fmt: skip
    clauses += _int_range(
        "revenue.value", min_revenue_usd, max_revenue_usd,
        lo_name="min_revenue_usd", hi_name="max_revenue_usd",
    )  # fmt: skip
    if ownership is not None:
        if ownership not in OWNERSHIP:
            raise DQLBuildError(f"ownership must be one of: {', '.join(OWNERSHIP)}")
        clauses.append("isPublic:true" if ownership == "public" else "isPublic:false")
    return _finish(clauses, len(clauses) - 1)


def build_person_query(
    *,
    name: str | None = None,
    employer: str | None = None,
    title: str | None = None,
    city: str | None = None,
    country: str | None = None,
) -> str:
    clauses = ["type:Person"]
    _text(clauses, "name", name, field="name")
    employer_c, title_c = _clean(employer), _clean(title)
    if employer_c and title_c:
        # Separate clauses could match two different jobs.
        clauses.append(
            f"employments.{{employer.name:{quote(employer_c, field='employer')} "
            f"title:{quote(title_c, field='title')}}}"
        )
    else:
        _text(clauses, "employments.employer.name", employer_c, field="employer")
        _text(clauses, "employments.title", title_c, field="title")
    _text(clauses, "location.city.name", city, field="city")
    _text(clauses, "location.country.name", country, field="country")
    return _finish(clauses, len(clauses) - 1)


def build_news_query(
    *,
    mentions: str | None = None,
    text: str | None = None,
    title: str | None = None,
    publisher: str | None = None,
    language: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> str:
    clauses = ["type:Article"]
    _text(clauses, "tags.label", mentions, field="mentions")
    _text(clauses, "text", text, field="text")
    _text(clauses, "title", title, field="title")
    _text(clauses, "siteName", publisher, field="publisher")
    content_filters = len(clauses) - 1
    lang = _clean(language)
    if lang is not None:
        if not LANGUAGE_RE.match(lang):
            raise DQLBuildError("language must be a two-letter lowercase code, e.g. 'en'")
        clauses.append(f'language:"{lang}"')
    since_c, until_c = _clean(since), _clean(until)
    since_d = _iso_date(since_c, field="since") if since_c else None
    until_d = _iso_date(until_c, field="until") if until_c else None
    if since_d and until_d and since_d > until_d:
        raise DQLBuildError("since must not be after until")
    if since_d:
        clauses.append(f'date>="{since_d}"')
    if until_d:
        clauses.append(f'date<="{until_d}"')
    if content_filters == 0:
        # A bare language or date filter matches too much and can time out.
        raise DQLBuildError("Provide at least one of: mentions, text, title or publisher.")
    return " ".join([*clauses, "sortBy:date"])
