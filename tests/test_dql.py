import pytest

from agentscope_diffbot._dql import (
    DQLBuildError,
    build_news_query,
    build_organization_query,
    build_person_query,
)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"name": "Diffbot"}, 'type:Organization name:"Diffbot"'),
        ({"homepage": "https://www.Example.com/"}, 'type:Organization homepageUri:"Example.com"'),
        ({"homepage": "example.com"}, 'type:Organization homepageUri:"example.com"'),
        (
            {"industry": "Software Companies"},
            'type:Organization categories.name:"Software Companies"',
        ),
        ({"city": "Menlo Park"}, 'type:Organization location.city.name:"Menlo Park"'),
        ({"country": "France"}, 'type:Organization location.country.name:"France"'),
        ({"min_employees": 10}, "type:Organization nbEmployees>=10"),
        ({"max_employees": 50}, "type:Organization nbEmployees<=50"),
        (
            {"min_revenue_usd": 1, "max_revenue_usd": 9},
            "type:Organization revenue.value>=1 revenue.value<=9",
        ),
        ({"ownership": "public"}, "type:Organization isPublic:true"),
        ({"ownership": "private"}, "type:Organization isPublic:false"),
        (
            {"name": "A", "industry": "B", "min_employees": 5, "ownership": "private"},
            'type:Organization name:"A" categories.name:"B" nbEmployees>=5 isPublic:false',
        ),
    ],
)
def test_organization(kwargs, expected):
    assert build_organization_query(**kwargs) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"name": "Ada"}, 'type:Person name:"Ada"'),
        ({"employer": "Diffbot"}, 'type:Person employments.employer.name:"Diffbot"'),
        ({"title": "CTO"}, 'type:Person employments.title:"CTO"'),
        (
            {"city": "Paris", "country": "France"},
            'type:Person location.city.name:"Paris" location.country.name:"France"',
        ),
    ],
)
def test_person(kwargs, expected):
    assert build_person_query(**kwargs) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"mentions": "Diffbot"}, 'type:Article tags.label:"Diffbot" sortBy:date'),
        ({"text": "ai"}, 'type:Article text:"ai" sortBy:date'),
        ({"title": "t"}, 'type:Article title:"t" sortBy:date'),
        ({"publisher": "Reuters"}, 'type:Article siteName:"Reuters" sortBy:date'),
        ({"text": "ai", "language": "en"}, 'type:Article text:"ai" language:"en" sortBy:date'),
        (
            {"title": "t", "since": "2024-01-05T10:00:00Z", "until": "2024-02-01"},
            'type:Article title:"t" date>="2024-01-05" date<="2024-02-01" sortBy:date',
        ),
    ],
)
def test_news(kwargs, expected):
    assert build_news_query(**kwargs) == expected


def test_injection_is_escaped():
    q = build_organization_query(name='foo" OR type:Person')
    assert q == 'type:Organization name:"foo\\" OR type:Person"'
    assert q.count("type:") == 2  # the literal stays inside the quoted value


@pytest.mark.parametrize(
    ("value", "quoted"),
    [("a\\b", '"a\\\\b"'), ("abc\\", '"abc\\\\"'), ('a\\"b', '"a\\\\\\"b"')],
)
def test_backslashes(value, quoted):
    assert build_person_query(name=value) == f"type:Person name:{quoted}"


@pytest.mark.parametrize("value", ["Société Générale", "東京"])
def test_unicode_preserved(value):
    assert f'name:"{value}"' in build_organization_query(name=value)


@pytest.mark.parametrize("value", ["a\nb", "a\tb", "a\x00b", "a\rb"])
def test_control_chars_rejected(value):
    with pytest.raises(DQLBuildError, match="single line"):
        build_organization_query(name=value)


def test_too_long_rejected():
    with pytest.raises(DQLBuildError):
        build_organization_query(name="x" * 201)
    build_organization_query(name="x" * 200)


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_empty_is_absent(empty):
    assert build_organization_query(name="A", city=empty) == 'type:Organization name:"A"'
    with pytest.raises(DQLBuildError, match="at least one"):
        build_organization_query(name=empty)


def test_no_filters_raises():
    with pytest.raises(DQLBuildError):
        build_person_query()
    with pytest.raises(DQLBuildError):
        build_news_query()


def test_bad_ownership_and_language():
    with pytest.raises(DQLBuildError):
        build_organization_query(ownership="nonprofit")
    for lang in ("english", "EN", "e"):
        with pytest.raises(DQLBuildError):
            build_news_query(text="x", language=lang)


@pytest.mark.parametrize("bad", [-1, True, 1.5, "3"])
def test_bad_numbers(bad):
    with pytest.raises(DQLBuildError):
        build_organization_query(min_employees=bad)


def test_min_gt_max():
    with pytest.raises(DQLBuildError):
        build_organization_query(min_employees=10, max_employees=5)


def test_bad_dates():
    with pytest.raises(DQLBuildError):
        build_news_query(text="x", since="yesterday")
    with pytest.raises(DQLBuildError, match="after"):
        build_news_query(text="x", since="2024-02-01", until="2024-01-01")


def test_employer_and_title_must_match_the_same_job():
    assert build_person_query(employer="Acme", title="CEO") == (
        'type:Person employments.{employer.name:"Acme" title:"CEO"}'
    )


@pytest.mark.parametrize("homepage", ["https://www./", "http://", "www.", "/about"])
def test_homepage_without_domain_is_rejected(homepage):
    with pytest.raises(DQLBuildError, match="homepage"):
        build_organization_query(name="A", homepage=homepage)


@pytest.mark.parametrize(
    "homepage",
    ["https://www.example.com/about?x=1", "example.com?x=1", "http://example.com#top"],
)
def test_homepage_keeps_only_the_host(homepage):
    assert build_organization_query(homepage=homepage) == (
        'type:Organization homepageUri:"example.com"'
    )


def test_whole_floats_are_integers():
    assert build_organization_query(min_employees=10.0) == "type:Organization nbEmployees>=10"


@pytest.mark.parametrize(
    "kwargs", [{"language": "en"}, {"since": "2024-01-01"}, {"until": "2024-01-01"}]
)
def test_news_needs_a_content_filter(kwargs):
    with pytest.raises(DQLBuildError, match="mentions, text, title or publisher"):
        build_news_query(**kwargs)
