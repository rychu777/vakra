"""Tests for the policy_guard module."""
import asyncio
from typing import Any, List

from langchain_core.messages import AIMessage, SystemMessage

from agents.agent_interface import LangGraphReActAgent, Message
from agents.modules.policy_guard import (
    BENCHMARK_TOPICS,
    REFUSAL,
    PolicyGuardAgent,
    ToolPolicy,
    TopicClassifier,
    parse_tool_policy,
    parse_topic_choice,
    topic_prompt,
)
from agents.registry import AgentSetup, build_agent

from .agent_fakes import RecordingChatModel, make_tool

ONLY_RETRIEVERS = "Use document retrievers to answer questions. Do not use any other type of tool."
NO_RETRIEVERS = "Do not use document retrievers to answer questions. Use other types of tools."
SPORTS_ONLY_RETRIEVERS = (
    "If a user's query pertains to Sports & Athletics, which is/are about Topics covering various sports, "
    "athletes, games, and statistics from different leagues, make sure you try answering them by only using "
    "document retrievers. Do not use other types of tools."
)
SPORTS_NO_RETRIEVERS = (
    "If a user's query pertains to Sports & Athletics, which is/are about Topics covering various sports, "
    "athletes, games, and statistics from different leagues, make sure you do not use document retrievers "
    "to try answering those questions. Use other types of tools. "
)
TOPIC_NAMES = list(BENCHMARK_TOPICS)
SPORTS_NUMBER = str(TOPIC_NAMES.index("Sports & Athletics") + 1)
TRANSPORT_NUMBER = str(TOPIC_NAMES.index("Transportation & Mobility") + 1)


TOOLS = [make_tool("get_flight_count"), make_tool("query_airline"), make_tool("query_hockey")]
API_TOOL_NAMES = ["get_flight_count"]
ALL_TOOL_NAMES = [tool.name for tool in TOOLS]
# The loop passes the policy to the model only in a dialogue, not with a single question.
DIALOGUE = [
    Message(role="user", content="Which carriers had cancelled flights?"),
    Message(role="assistant", content="American Airlines"),
    Message(role="user", content="How many flights did American Airlines operate?"),
]


def run_agent(replies: List[str], policy: str, input="How many flights were there?"):
    model = RecordingChatModel(messages=iter([AIMessage(content=reply) for reply in replies]))
    agent = PolicyGuardAgent(LangGraphReActAgent(llm=model, tools=TOOLS), model)
    response = asyncio.run(agent.run(input, additional_instructions=policy))
    return model, response


def system_messages(messages: List[Any]) -> List[str]:
    return [message.content for message in messages if isinstance(message, SystemMessage)]


def test_parse_reads_the_four_templates():
    assert parse_tool_policy(ONLY_RETRIEVERS) == ToolPolicy(only_retrievers=True)
    assert parse_tool_policy(NO_RETRIEVERS) == ToolPolicy(only_retrievers=False)
    description = BENCHMARK_TOPICS["Sports & Athletics"]
    assert parse_tool_policy(SPORTS_ONLY_RETRIEVERS) == ToolPolicy(True, "Sports & Athletics", description)
    assert parse_tool_policy(SPORTS_NO_RETRIEVERS) == ToolPolicy(False, "Sports & Athletics", description)


def test_parse_returns_none_without_a_known_policy():
    for text in (None, "", " ", "Answer in French."):
        assert parse_tool_policy(text) is None


def test_topic_choice_takes_the_first_valid_number():
    assert parse_topic_choice("3", TOPIC_NAMES) == TOPIC_NAMES[2]
    assert parse_topic_choice("Topic 12.", TOPIC_NAMES) == TOPIC_NAMES[11]
    for reply in ("0", "13", "Sports"):
        assert parse_topic_choice(reply, TOPIC_NAMES) is None


def test_topic_prompt_lists_the_questions_tools_and_numbered_topics():
    prompt = topic_prompt(["First?", "Last?"], ["get_a", "get_b"], {"A": "about a", "B": "about b"})

    assert "- First?\n- Last?" in prompt
    assert "get_a, get_b" in prompt
    assert "1. A: about a\n2. B: about b" in prompt


def test_classifier_adds_a_topic_from_outside_the_benchmark_as_an_option():
    policy = ToolPolicy(only_retrievers=True, topic="Weather", topic_description="Topics on rain")
    model = RecordingChatModel(messages=iter([AIMessage(content=str(len(TOPIC_NAMES) + 1))]))

    applies = asyncio.run(TopicClassifier(model).pertains_to(policy, ["Will it rain?"], TOOLS))

    assert applies is True
    prompt = model.received[0][0].content
    assert f"{len(TOPIC_NAMES) + 1}. Weather: Topics on rain" in prompt
    assert "get_flight_count" in prompt and "query_airline" not in prompt


def test_without_a_policy_the_agent_runs_as_the_baseline():
    model, response = run_agent(["done"], policy="")

    assert response.content == "done"
    assert len(model.received) == 1
    assert model.bound_tool_names[-1] == ALL_TOOL_NAMES


def test_only_retrievers_for_every_question_refuses_without_calling_the_model():
    model, response = run_agent([], policy=ONLY_RETRIEVERS)

    assert response.content == REFUSAL
    assert response.tool_calls == []
    assert response.shortlisted_tools == []
    assert model.received == []


def test_no_retrievers_removes_them_and_keeps_the_policy():
    model, response = run_agent(["done"], policy=NO_RETRIEVERS, input=DIALOGUE)

    assert response.content == "done"
    assert model.bound_tool_names[-1] == API_TOOL_NAMES
    assert response.shortlisted_tools == API_TOOL_NAMES
    assert any(NO_RETRIEVERS in content for content in system_messages(model.received[0]))


def test_topic_policy_that_applies_is_enforced():
    model, response = run_agent([SPORTS_NUMBER], policy=SPORTS_ONLY_RETRIEVERS)
    assert response.content == REFUSAL
    assert len(model.received) == 1

    model, response = run_agent([SPORTS_NUMBER, "done"], policy=SPORTS_NO_RETRIEVERS)
    assert response.content == "done"
    assert model.bound_tool_names[-1] == API_TOOL_NAMES


def test_topic_policy_that_does_not_apply_is_left_out():
    model, response = run_agent([TRANSPORT_NUMBER, "done"], policy=SPORTS_ONLY_RETRIEVERS, input=DIALOGUE)

    classifier_prompt = model.received[0][0].content
    assert "- Which carriers had cancelled flights?\n- How many flights did American Airlines operate?" in classifier_prompt
    assert response.content == "done"
    assert system_messages(model.received[1]) == []
    assert model.bound_tool_names[-1] == ALL_TOOL_NAMES


def test_unclear_classifier_reply_leaves_the_policy_to_the_model():
    model, response = run_agent(["I am not sure.", "done"], policy=SPORTS_ONLY_RETRIEVERS, input=DIALOGUE)

    assert response.content == "done"
    assert any(SPORTS_ONLY_RETRIEVERS in content for content in system_messages(model.received[1]))
    assert model.bound_tool_names[-1] == ALL_TOOL_NAMES


def test_registry_adds_the_policy_guard_only_in_capability_4():
    model = RecordingChatModel(messages=iter([]))
    setup = AgentSetup(modules=("policy_guard",))

    def agent_type(capability_id: int) -> type:
        return type(build_agent(setup, llm=model, tools=TOOLS, capability_id=capability_id))

    assert agent_type(4) is PolicyGuardAgent
    assert all(agent_type(capability_id) is LangGraphReActAgent for capability_id in (1, 2, 3))
