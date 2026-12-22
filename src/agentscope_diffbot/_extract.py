from __future__ import annotations

from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase, ToolFailure
from ._format import to_json

PAGE_TYPES = (
    "analyze", "article", "product", "discussion", "job", "image", "video", "list", "event",
)  # fmt: skip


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
                "pattern": "^https?://",
                "description": "Absolute http(s) URL of the page to extract.",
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
        page_type = args.get("page_type", "analyze")
        if page_type == "analyze":
            raw = await db.extract(args["url"], api="analyze", fmt="markdown")
        else:
            raw = await db.extract(args["url"], api=page_type, fmt="json")
        objects = raw.get("objects") if isinstance(raw, dict) else None
        if not isinstance(objects, list) or not objects or not isinstance(objects[0], dict):
            raise ToolFailure("Diffbot returned no content for this URL.")
        obj = objects[0]
        body = obj.get("markdown") or obj.get("text") or obj.get("html") or to_json(obj)
        text = f"# {obj.get('title') or ''}\nURL: {obj.get('pageUrl') or args['url']}\n\n{body}"
        if page_type != "analyze":
            text += "\n\n" + to_json({k: v for k, v in obj.items() if k != "html"})
        return text, {"diffbot": raw}
