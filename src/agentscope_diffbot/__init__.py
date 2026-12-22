"""Diffbot tools for AgentScope 2.x agents."""

from importlib.metadata import PackageNotFoundError, version

from ._base import DiffbotToolBase
from ._client import TOKEN_ENV_VAR, MissingTokenError
from ._dql import DQLBuildError
from ._extract import DiffbotExtract
from ._kg_query import DiffbotKGQuery
from ._llm_ask import DiffbotLLMAsk
from ._news_search import DiffbotNewsSearch
from ._organization_search import DiffbotOrganizationSearch
from ._person_search import DiffbotPersonSearch
from ._tools import DiffbotTools
from ._web_search import DiffbotWebSearch

try:
    __version__ = version("agentscope-diffbot")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "DQLBuildError",
    "DiffbotExtract",
    "DiffbotKGQuery",
    "DiffbotLLMAsk",
    "DiffbotNewsSearch",
    "DiffbotOrganizationSearch",
    "DiffbotPersonSearch",
    "DiffbotToolBase",
    "DiffbotTools",
    "DiffbotWebSearch",
    "MissingTokenError",
    "TOKEN_ENV_VAR",
    "__version__",
]
