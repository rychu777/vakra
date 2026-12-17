"""A fake chat model and tools for agent tests that run without a model server or MCP."""
from typing import Any, List

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import Field


class RecordingChatModel(GenericFakeChatModel):
    """Returns the given responses in order and records the messages and tools of every call."""

    received: List[List[Any]] = Field(default_factory=list)
    bound_tool_names: List[List[str]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names.append([tool.name for tool in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def recording_model(*replies: str) -> RecordingChatModel:
    return RecordingChatModel(messages=iter([AIMessage(content=reply) for reply in replies]))


def make_tool(name: str) -> StructuredTool:
    async def call(question: str) -> str:
        """Answer a question."""
        return f"{name} result"

    return StructuredTool.from_function(coroutine=call, name=name)
