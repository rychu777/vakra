"""Tests for putting the agent together from a loop, modules and a tool shortlist."""
import asyncio
from typing import List

import pytest

from agents import registry
from agents.agent_interface import AgentWrapper, LangGraphReActAgent, Message
from agents.components.tool_shortlister import ToolSelection
from agents.modules.shortlist import ShortlistAgent
from agents.plan_execute_agent import PlanExecuteAgent
from agents.registry import AgentSetup, Module, build_agent

from .agent_fakes import make_tool, recording_model

TOOLS = [make_tool("get_flight_count"), make_tool("get_airport_name"), make_tool("query_airline")]
ALL_TOOL_NAMES = [tool.name for tool in TOOLS]
DIALOGUE = [
    Message(role="user", content="Which carriers had cancelled flights?"),
    Message(role="assistant", content="American Airlines"),
    Message(role="user", content="How many flights did American Airlines operate?"),
]


class FirstToolsShortlister:
    """Keeps the first top_k tools and records what it was given."""

    def __init__(self, top_k: int):
        self.top_k = top_k
        self.encoded_names: List[str] = []
        self.calls: List[tuple] = []

    def encode_tools(self, tools):
        self.encoded_names = [tool.name for tool in tools]

    def select(self, query, tools):
        self.calls.append((query, [tool.name for tool in tools]))
        return ToolSelection(tools[:self.top_k], ranked=len(tools) > self.top_k)


class LoggingModule(AgentWrapper):
    """Writes its name to a shared log when it acts."""

    def __init__(self, inner, name: str, log: List[str]):
        super().__init__(inner)
        self.name = name
        self.log = log

    async def run(self, input, additional_instructions=None, allowed_tools=None):
        self.log.append(self.name)
        return await self.inner.run(input, additional_instructions, allowed_tools)


class DropFirstToolModule(AgentWrapper):
    """Takes the first tool away from the agents inside it."""

    async def run(self, input, additional_instructions=None, allowed_tools=None):
        tools = self.tools if allowed_tools is None else allowed_tools
        return await self.inner.run(input, additional_instructions, tools[1:])


@pytest.fixture
def first_tools_shortlister(monkeypatch):
    monkeypatch.setitem(registry.SHORTLISTERS, "first", FirstToolsShortlister)
    return "first"


@pytest.fixture
def module_log(monkeypatch) -> List[str]:
    log: List[str] = []
    modules = {
        "first": Module(wrap=lambda agent, llm: LoggingModule(agent, "first", log), capabilities=frozenset({2, 4})),
        "second": Module(wrap=lambda agent, llm: LoggingModule(agent, "second", log)),
        "drop_first_tool": Module(wrap=lambda agent, llm: DropFirstToolModule(agent)),
    }
    monkeypatch.setattr(registry, "MODULES", modules)
    return log


def innermost(agent):
    while isinstance(agent, AgentWrapper):
        agent = agent.inner
    return agent


def test_default_setup_is_the_plain_loop():
    agent = build_agent(AgentSetup(), recording_model(), TOOLS, capability_id=2)

    assert type(agent) is LangGraphReActAgent


def test_shortlist_wraps_the_loop_only_when_it_drops_tools(first_tools_shortlister):
    model = recording_model()

    agent = build_agent(AgentSetup(top_k_tools=2, shortlister=first_tools_shortlister), model, TOOLS, capability_id=2)
    assert type(agent) is ShortlistAgent
    assert type(agent.inner) is LangGraphReActAgent
    assert agent.shortlister.encoded_names == ALL_TOOL_NAMES

    agent = build_agent(AgentSetup(top_k_tools=3, shortlister=first_tools_shortlister), model, TOOLS, capability_id=2)
    assert type(agent) is LangGraphReActAgent


def test_loop_uses_only_the_allowed_tools():
    model = recording_model("done", "done")
    agent = LangGraphReActAgent(llm=model, tools=TOOLS)

    response = asyncio.run(agent.run("How many flights?", allowed_tools=TOOLS[:1]))
    assert model.bound_tool_names[-1] == ["get_flight_count"]
    assert response.shortlisted_tools == ["get_flight_count"]
    assert response.all_tools == ALL_TOOL_NAMES

    response = asyncio.run(agent.run("How many flights?"))
    assert response.shortlisted_tools == ALL_TOOL_NAMES


def test_shortlist_picks_from_the_allowed_tools_for_the_last_question():
    model = recording_model("done")
    agent = ShortlistAgent(LangGraphReActAgent(llm=model, tools=TOOLS), FirstToolsShortlister(top_k=1))

    response = asyncio.run(agent.run(DIALOGUE, allowed_tools=TOOLS[1:]))

    assert agent.shortlister.calls == [(DIALOGUE[-1].content, ["get_airport_name", "query_airline"])]
    assert model.bound_tool_names[-1] == ["get_airport_name"]
    assert response.shortlisted_tools == ["get_airport_name"]


def test_modules_act_in_registry_order_and_only_in_their_capabilities(module_log):
    setup = AgentSetup(modules=("second", "first"))

    asyncio.run(build_agent(setup, recording_model("done"), TOOLS, capability_id=2).run("How many flights?"))
    assert module_log == ["first", "second"]

    module_log.clear()
    asyncio.run(build_agent(setup, recording_model("done"), TOOLS, capability_id=3).run("How many flights?"))
    assert module_log == ["second"]


def test_shortlist_picks_from_what_the_modules_left(module_log, first_tools_shortlister):
    model = recording_model("done")
    setup = AgentSetup(modules=("drop_first_tool",), top_k_tools=1, shortlister=first_tools_shortlister)
    agent = build_agent(setup, model, TOOLS, capability_id=2)

    asyncio.run(agent.run("Which airport?"))

    assert agent.inner.shortlister.calls == [("Which airport?", ["get_airport_name", "query_airline"])]
    assert model.bound_tool_names[-1] == ["get_airport_name"]


def test_initial_data_reaches_the_loop_through_the_wrappers(module_log, first_tools_shortlister):
    setup = AgentSetup(modules=("second",), top_k_tools=1, shortlister=first_tools_shortlister)
    agent = build_agent(setup, recording_model(), TOOLS, capability_id=1)

    agent.set_initial_data({"handle": "initial_1", "num_records": 3})

    loop = innermost(agent)
    assert loop._initial_data_handle == "initial_1"
    assert loop._initial_data_peek["num_records"] == 3


@pytest.mark.parametrize(
    "setup_arguments",
    [
        dict(loop="planner"),
        dict(modules=("unknown",)),
        dict(shortlister="unknown"),
        dict(shortlister="hybrid", top_k_tools=128),
        dict(shortlister="hybrid", top_k_tools=0),
    ],
)
def test_bad_setups_are_rejected(setup_arguments):
    setup = AgentSetup(**setup_arguments)

    assert setup.problems()
    with pytest.raises(ValueError):
        build_agent(setup, recording_model(), TOOLS, capability_id=2)


@pytest.mark.parametrize(
    "setup_arguments",
    [
        dict(loop="plan_execute"),
        dict(loop="plan_execute_fewshot"),
        dict(shortlister="hybrid", top_k_tools=20),
        dict(loop="plan_execute_fewshot", shortlister="hybrid", top_k_tools=60),
        dict(loop="plan_execute_fewshot", modules=("policy_guard",), shortlister="hybrid", top_k_tools=20),
    ],
)
def test_registered_parts_combine(setup_arguments):
    assert AgentSetup(**setup_arguments).problems() == []


def test_planner_loop_gets_the_shortlisted_tools(first_tools_shortlister):
    model = recording_model('{"steps": []}', '{"steps": []}', "No tool fits.")
    setup = AgentSetup(loop="plan_execute", top_k_tools=1, shortlister=first_tools_shortlister)
    agent = build_agent(setup, model, TOOLS, capability_id=2)
    assert type(agent) is ShortlistAgent
    assert type(agent.inner) is PlanExecuteAgent

    response = asyncio.run(agent.run("How many flights?"))

    planner_prompt = model.received[0][-1].content
    assert "get_flight_count" in planner_prompt
    assert "get_airport_name" not in planner_prompt
    assert response.shortlisted_tools == ["get_flight_count"]
    assert response.all_tools == ALL_TOOL_NAMES


def test_shortlist_records_its_selection_in_the_response():
    class RerankingShortlister:
        top_k = 1

        def encode_tools(self, tools):
            pass

        def select(self, query, tools):
            return ToolSelection(tools[-1:], candidates=tools[1:], ranked=True)

    model = recording_model("done")
    agent = ShortlistAgent(LangGraphReActAgent(llm=model, tools=TOOLS), RerankingShortlister())

    response = asyncio.run(agent.run("Which airline?"))

    assert response.shortlisted_tools == ["query_airline"]
    assert response.candidate_tools == ["get_airport_name", "query_airline"]
    assert response.ranking_applied
    assert response.tool_selection_s >= 0
