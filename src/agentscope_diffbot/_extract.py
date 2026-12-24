from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlsplit

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase, ToolFailure
from ._format import to_json

PAGE_TYPES = (
    "analyze", "article", "product", "discussion", "job", "image", "video", "list", "event",
)  # fmt: skip

MAX_URL_LEN = 2048
# How long Diffbot may spend fetching the page; passing it also makes the SDK keep the
# client timeout at least 10 s longer.
FETCH_TIMEOUT_MS = 30_000
_BODY_KEYS = ("content", "markdown", "text")
_SPACE_OR_CONTROL = re.compile(r"[\s\x00-\x1f\x7f-\x9f]")


def _ip_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """``host`` as an IP address, or ``None`` if it is a name. Never does a DNS lookup."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:  # short, octal, hex and integer IPv4 forms, e.g. 127.1 or 2130706433
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _validate_url(url: str) -> str:
    """Return ``url`` with a lowercase scheme, or raise :class:`ToolFailure`."""
    if len(url) > MAX_URL_LEN:
        raise ToolFailure(f"url must be at most {MAX_URL_LEN} characters")
    if _SPACE_OR_CONTROL.search(url):
        raise ToolFailure("url must not contain whitespace or control characters")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # raises ValueError for a bad port
    except ValueError:
        raise ToolFailure("url is not a valid URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ToolFailure("url must be an absolute http(s) URL")
    if "@" in parts.netloc:
        raise ToolFailure("url must not contain credentials")
    host = host.rstrip(".")
    address = _ip_address(host)
    if host == "localhost" or host.endswith(".localhost"):
        raise ToolFailure("url must point to a public host")
    if address is not None:
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global:
            raise ToolFailure("url must point to a public host")
    # The SDK only recognises a lowercase scheme.
    return parts.scheme + url[len(parts.scheme) :]


def _without_html(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_html(v) for k, v in value.items() if k != "html"}
    if isinstance(value, list):
        return [_without_html(v) for v in value]
    return value


def _render_object(obj: dict[str, Any], page_type: str, url: str) -> str:
    """Title and URL, the typed fields (if wanted), then the body once. Never raw HTML."""
    body = next(
        (obj[k] for k in _BODY_KEYS if isinstance(obj.get(k), str) and obj[k].strip()), None
    )
    parts = [f"# {obj.get('title') or ''}\nURL: {obj.get('pageUrl') or url}"]
    if page_type != "analyze" or body is None:
        fields = {k: v for k, v in obj.items() if k not in _BODY_KEYS}
        parts.append(to_json(_without_html(fields)))
    if body is not None:
        parts.append(body)
    return "\n\n".join(parts)


def _render_objects(
    objects: list[dict[str, Any]], page_type: str, url: str, limit: int
) -> tuple[str, int]:
    """Whole objects until the budget runs out; the first is always included."""
    blocks = [_render_object(objects[0], page_type, url)]
    for obj in objects[1:]:
        block = _render_object(obj, page_type, url)
        if len("\n\n".join([*blocks, block])) > limit:
            break
        blocks.append(block)
    text = "\n\n".join(blocks)
    left_out = len(objects) - len(blocks)
    if left_out:
        # At the start, so that truncation cannot cut it off.
        text = (
            f"Showing {len(blocks)} of {len(objects)} objects "
            f"({left_out} left out to fit the output limit).\n\n{text}"
        )
    return text, len(blocks)


class DiffbotExtract(DiffbotToolBase):
    name = "diffbot_extract"
    description = (
        "Fetch a web page by URL and extract its clean content with Diffbot. By default "
        "returns the page as Markdown (title, URL, body). Optionally set page_type "
        "(article, product, discussion, job, image, video, list, event) to get structured "
        "fields for that kind of page."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Absolute http(s) URL of a public web page to extract.",
            },
            "page_type": {
                "type": "string",
                "enum": list(PAGE_TYPES),
                "default": "analyze",
                "description": "Page type. 'analyze' (default) auto-detects and returns Markdown.",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        url = _validate_url(args["url"])
        page_type = args.get("page_type", "analyze")
        fmt = "markdown" if page_type == "analyze" else "json"
        raw = await db.extract(url, api=page_type, fmt=fmt, timeout=FETCH_TIMEOUT_MS)
        found: Any = raw.get("objects") if isinstance(raw, dict) else None
        objects: list[dict[str, Any]] = (
            [o for o in found if isinstance(o, dict)] if isinstance(found, list) else []
        )
        if not objects:
            raise ToolFailure("Diffbot returned no content for this URL.")
        text, shown = _render_objects(objects, page_type, url, self._max_output_chars)
        results = [
            {
                "title": o.get("title"),
                "url": o.get("pageUrl") or url,
                "type": o.get("type"),
            }
            for o in objects[:shown]
        ]
        return text, self._metadata({"results": results}, raw)
