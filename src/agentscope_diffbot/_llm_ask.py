from __future__ import annotations

import json
from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase


class DiffbotLLMAsk(DiffbotToolBase):
    name = "diffbot_llm_ask"
    description = (
        "Ask Diffbot's LLM a factual question. It grounds its answer in live web and "
        "Diffbot Knowledge Graph data and cites sources. Optionally pass a JSON Schema to "
        "get a structured JSON answer."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "minLength": 1, "description": "The question."},
            "json_schema": {
                "type": "object",
                "description": "Optional JSON Schema the answer must conform to.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    }

    async def _run(self, db: DiffbotAsync, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        messages: Any = [{"role": "user", "content": args["question"]}]
        schema = args.get("json_schema")
        if schema:
            result: Any = await db.ask_json(messages, schema)
            text = json.dumps(result, ensure_ascii=False, indent=2)
        else:
            text = "".join([chunk async for chunk in db.ask(messages)])
            result = text
        return text, {"answer": result}
