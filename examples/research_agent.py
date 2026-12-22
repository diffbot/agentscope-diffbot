"""Research agent with Diffbot web search, page extraction and organization search.

Run with OPENAI_API_KEY and DIFFBOT_API_TOKEN set:

    uv run python examples/research_agent.py "What does Diffbot do and how big is it?"
"""

import asyncio
import os
import sys

from agentscope.agent import Agent
from agentscope.credential import OpenAICredential
from agentscope.message import UserMsg
from agentscope.model import OpenAIChatModel
from agentscope.tool import Toolkit

from agentscope_diffbot import DiffbotTools


async def main(question: str) -> None:
    async with DiffbotTools() as diffbot:  # reads DIFFBOT_API_TOKEN
        wanted = {"diffbot_web_search", "diffbot_extract", "diffbot_organization_search"}
        toolkit = Toolkit(tools=[t for t in diffbot.tools() if t.name in wanted])
        agent = Agent(
            name="researcher",
            system_prompt=(
                "You are a research assistant. Use the Diffbot tools to find and read sources, "
                "look up companies, and cite the URLs you used."
            ),
            model=OpenAIChatModel(
                credential=OpenAICredential(api_key=os.environ["OPENAI_API_KEY"]),
                model="gpt-4.1",
            ),
            toolkit=toolkit,
        )
        reply = await agent.reply(UserMsg("user", question))
        print(reply.get_text_content())


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What does Diffbot do?"))
