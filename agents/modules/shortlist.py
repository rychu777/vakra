"""The tool shortlist as a step before the loop.

ShortlistAgent picks the tools the loop sees for an item. It picks from the tools it is allowed to use,
so a module that acts before it, such as one that removes tools, also shrinks what it picks from.
"""
import logging
import time
from typing import List, Protocol, Union

from langchain_core.tools import StructuredTool

from agents.agent_interface import AgentInterface, AgentResponse, AgentWrapper, Message, last_user_question
from agents.components.tool_shortlister import ToolSelection

logger = logging.getLogger(__name__)


class Shortlister(Protocol):
    """What ShortlistAgent needs from a shortlister, e.g. the organizers' ToolShortlister."""

    top_k: int

    def encode_tools(self, tools: list) -> None:
        """Prepare for shortlisting from these tools, the domain's whole catalog."""

    def select(self, query: str, tools: list) -> ToolSelection:
        """Pick at most top_k of the tools, the ones most relevant to the query.

        tools is a subset of the catalog given to encode_tools; the selection must not leave it.
        """


class ShortlistAgent(AgentWrapper):
    """Runs the inner agent with the tools the shortlister picks for the item's question."""

    def __init__(self, inner: AgentInterface, shortlister: Shortlister):
        super().__init__(inner)
        self.shortlister = shortlister
        self.shortlister.encode_tools(inner.tools)
        logger.debug("ShortlistAgent: top_k=%d over %d tools", shortlister.top_k, len(inner.tools))

    async def run(
        self,
        input: Union[str, List[Message]],
        additional_instructions: str | None = None,
        allowed_tools: List[StructuredTool] | None = None,
    ) -> AgentResponse:
        candidates = self.tools if allowed_tools is None else allowed_tools
        start = time.perf_counter()
        selection = self.shortlister.select(last_user_question(input), candidates)
        selection_s = time.perf_counter() - start
        logger.debug("ShortlistAgent: shortlisted %d of %d tools in %.1f s", len(selection.tools), len(candidates),
                     selection_s)
        response = await self.inner.run(input, additional_instructions, selection.tools)
        if selection.candidates is not None:
            response.candidate_tools = [tool.name for tool in selection.candidates]
        response.ranking_applied = selection.ranked
        response.tool_selection_s = selection_s
        return response
