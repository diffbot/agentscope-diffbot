from __future__ import annotations

import json
import re
from typing import Any

from diffbot import DiffbotAsync

from ._base import DiffbotToolBase, ToolFailure

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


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
            "question": {
                "type": "string",
                "minLength": 1,
                "maxLength": 10_000,
                "description": "The question.",
            },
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
            answer = "".join([chunk async for chunk in db.ask(messages)])
            text = result = _THINK_BLOCK.sub("", answer).strip()
            if not text:
                raise ToolFailure("Diffbot returned an empty answer; try again.")
        return text, {"answer": result}
