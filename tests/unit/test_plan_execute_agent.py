"""Unit tests for agents/plan_execute_agent.py with a scripted chat model and local tools."""
import asyncio
import json
from typing import Any, List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from agents.agent_interface import Message
from agents.plan_execute_agent import PlanExecuteAgent, extract_json_object


class ScriptedChatModel(BaseChatModel):
    """Returns the given messages in order and records the prompts it received."""

    responses: List[AIMessage]
    prompts: List[List[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.prompts.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def make_tools():
    def get_team_id(team_name: str) -> str:
        """Id of a team by its name."""
        if team_name != "Boston Bruins":
            return json.dumps({"error": f"unknown team {team_name}"})
        return json.dumps([["BOS"]])

    def get_wins(team_id: str) -> str:
        """Number of wins of a team by its id."""
        return json.dumps([[42]])

    return [StructuredTool.from_function(get_team_id), StructuredTool.from_function(get_wins)]


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def plan(*steps) -> AIMessage:
    return AIMessage(content=json.dumps({"steps": [{"tool": t, "purpose": p} for t, p in steps]}))


def test_plan_execute_with_retry_after_tool_error():
    llm = ScriptedChatModel(responses=[
        plan(("get_team_id", "id of the Bruins"), ("get_wins", "wins of the team id from step 1")),
        tool_call("get_team_id", {"team_name": "Bruins"}, "a"),           # fails: unknown team
        tool_call("get_team_id", {"team_name": "Boston Bruins"}, "b"),    # retry succeeds
        tool_call("get_wins", {"team_id": "BOS"}, "c"),
        AIMessage(content="The Boston Bruins won 42 games."),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())

    response = asyncio.run(agent.run("How many games did the Boston Bruins win?"))

    assert response.content == "The Boston Bruins won 42 games."
    assert [c["tool_name"] for c in response.tool_calls] == ["get_team_id", "get_team_id", "get_wins"]
    assert response.tool_calls[-1]["arguments"] == {"team_id": "BOS"}
    assert response.metadata["mode"] == "plan_execute"
    assert response.metadata["replans"] == 0
    assert not llm.responses


def test_policy_reaches_the_planner_for_single_turn_questions():
    llm = ScriptedChatModel(responses=[plan(), plan(), AIMessage(content="No tool needed.")], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())

    asyncio.run(agent.run("Hi?", additional_instructions="Only use retrievers for sports."))

    assert "Only use retrievers for sports." in llm.prompts[0][1].content


def test_multiturn_history_is_shown_and_latest_question_used():
    llm = ScriptedChatModel(responses=[plan(), AIMessage(content="42")], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())
    conversation = [
        Message(role="user", content="How many wins did BOS have?"),
        Message(role="assistant", content="42"),
        Message(role="user", content="And repeat that?"),
    ]

    response = asyncio.run(agent.run(conversation))

    planner_prompt = llm.prompts[0][1].content
    assert "ASSISTANT: 42" in planner_prompt
    assert "Latest question: And repeat that?" in planner_prompt
    assert response.tool_calls == []


def test_unusable_plan_falls_back_to_react_with_the_same_tools(monkeypatch):
    llm = ScriptedChatModel(responses=[AIMessage(content="I am not sure.")], prompts=[])
    tools = make_tools()
    agent = PlanExecuteAgent(llm=llm, tools=tools)
    fallback_tools = []

    async def fake_react_run(self, input, additional_instructions=None, allowed_tools=None):
        from agents.agent_interface import AgentResponse
        fallback_tools.append(allowed_tools)
        return AgentResponse(content="react answer")

    monkeypatch.setattr("agents.agent_interface.LangGraphReActAgent.run", fake_react_run)
    response = asyncio.run(agent.run("Question?", allowed_tools=tools[1:]))

    assert response.content == "react answer"
    assert response.metadata["mode"] == "react_fallback"
    assert fallback_tools == [tools[1:]]


def test_planner_and_executor_see_only_the_allowed_tools():
    llm = ScriptedChatModel(responses=[
        plan(("get_wins", "wins of BOS")),
        tool_call("get_wins", {"team_id": "BOS"}, "a"),
        AIMessage(content="42 wins."),
    ], prompts=[])
    tools = make_tools()
    agent = PlanExecuteAgent(llm=llm, tools=tools)

    response = asyncio.run(agent.run("How many wins did BOS have?", allowed_tools=tools[1:]))

    planner_prompt = llm.prompts[0][1].content
    assert "get_wins" in planner_prompt
    assert "get_team_id" not in planner_prompt
    assert response.shortlisted_tools == ["get_wins"]
    assert response.all_tools == ["get_team_id", "get_wins"]


def test_extract_json_object_from_code_block():
    assert extract_json_object('Plan:\n```json\n{"steps": []}\n```') == {"steps": []}
    assert extract_json_object("no json here") is None


def test_empty_result_gets_one_correction():
    def get_destinations(origin: str) -> str:
        """Destinations of flights from an airport code."""
        return json.dumps({"destinations": ["ATL"] if origin == "ABY" else []})

    llm = ScriptedChatModel(responses=[
        plan(("get_destinations", "destinations from Albany")),
        tool_call("get_destinations", {"origin": "ALBachsen"}, "a"),   # empty result
        tool_call("get_destinations", {"origin": "ABY"}, "b"),
        AIMessage(content="ATL"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=[StructuredTool.from_function(get_destinations)])

    response = asyncio.run(agent.run("Where do flights from Albany go?"))

    assert [c["arguments"]["origin"] for c in response.tool_calls] == ["ALBachsen", "ABY"]
    assert "returned no data" in llm.prompts[2][-1].content


def test_is_empty_result():
    from agents.plan_execute_agent import is_empty_result
    assert is_empty_result('{"destinations": []}')
    assert is_empty_result("[]") and is_empty_result("[[]]")
    assert is_empty_result('{"handle": "filtered_1", "num_records": 0, "key_details": []}')
    assert not is_empty_result('[[0]]')
    assert not is_empty_result('{"city": "New York"}')
    assert not is_empty_result("Error: boom")


def make_table_tools():
    def filter_data(data_label: str, key_name: str, value: str) -> str:
        """Rows of a table where key_name equals value."""
        return json.dumps({"handle": f"filtered_{data_label}", "num_records": 2, "key_details": []})

    def compute_data_count(data_label: str, key_name: str) -> str:
        """Number of rows of a table."""
        return json.dumps(2 if data_label.startswith("filtered_") else 100)

    return [StructuredTool.from_function(filter_data), StructuredTool.from_function(compute_data_count)]


def test_capability_1_chains_handles_and_cleans_arguments():
    llm = ScriptedChatModel(responses=[
        AIMessage(content=json.dumps({"steps": [
            {"tool": "filter_data", "purpose": "rows of Miami", "input": 0},
            {"tool": "compute_data_count", "purpose": "count them"},   # no input: the previous step's table
        ]})),
        tool_call("filter_data", {"data_label": "made_up", "key_name": "city", "value": "Miami",
                                  "toolbench_rapidapi_key": ""}, "a"),
        tool_call("compute_data_count", {"data_label": "initial_1", "key_name": "id"}, "b"),
        AIMessage(content="2"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_table_tools(), initial_data_handle="initial_1")

    response = asyncio.run(agent.run("How many flights to Miami?"))

    first, second = response.tool_calls
    assert first["arguments"] == {"data_label": "initial_1", "key_name": "city", "value": "Miami"}
    # Without an explicit input the chain continues from step 1, even though the executor named the initial table.
    assert second["arguments"]["data_label"] == "filtered_initial_1"
    assert second["result"] == "2"


def test_capability_1_explicit_input_overrides_executor_handle():
    llm = ScriptedChatModel(responses=[
        AIMessage(content=json.dumps({"steps": [
            {"tool": "filter_data", "purpose": "rows of Miami", "input": 0},
            {"tool": "compute_data_count", "purpose": "count them", "input": 1},
        ]})),
        tool_call("filter_data", {"data_label": "initial_1", "key_name": "city", "value": "Miami"}, "a"),
        tool_call("compute_data_count", {"data_label": "initial_1", "key_name": "id"}, "b"),
        AIMessage(content="2"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_table_tools(), initial_data_handle="initial_1")

    response = asyncio.run(agent.run("How many flights to Miami?"))

    assert response.tool_calls[1]["arguments"]["data_label"] == "filtered_initial_1"
    assert response.tool_calls[1]["result"] == "2"


def test_plan_with_unknown_tool_is_repaired_once():
    llm = ScriptedChatModel(responses=[
        plan(("count", "count the wins")),
        plan(("get_wins", "wins of BOS")),
        tool_call("get_wins", {"team_id": "BOS"}, "a"),
        AIMessage(content="42"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())

    response = asyncio.run(agent.run("How many wins did BOS have?"))

    assert "do not exist: count" in llm.prompts[1][-1].content
    assert [c["tool_name"] for c in response.tool_calls] == ["get_wins"]
    assert response.metadata["plan"] == [{"tool": "get_wins", "purpose": "wins of BOS"}]


def test_long_history_is_truncated_and_nested_arguments_unwrapped():
    def aggregate(data_label: str, aggregation_operation: Any, key_name: str = "") -> str:
        """Aggregate a column."""
        return json.dumps(aggregation_operation)

    llm = ScriptedChatModel(responses=[
        plan(("aggregate", "count rows")),
        tool_call("aggregate", {"data_label": "t", "key_name": "",
                                "aggregation_operation": {"aggregation_operation": "count", "distinct": False}}, "a"),
        AIMessage(content="count"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=[StructuredTool.from_function(aggregate)])
    conversation = [
        Message(role="user", content="List all apps."),
        Message(role="assistant", content="x" * 100_000),
        Message(role="user", content="How many are there?"),
    ]

    response = asyncio.run(agent.run(conversation))

    assert len(llm.prompts[0][1].content) < 20_000
    assert response.tool_calls[0]["arguments"] == {"data_label": "t", "aggregation_operation": "count"}


def test_empty_plan_without_conversation_is_repaired_once():
    llm = ScriptedChatModel(responses=[
        plan(),
        plan(("get_wins", "wins of BOS")),
        tool_call("get_wins", {"team_id": "BOS"}, "a"),
        AIMessage(content="42"),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())

    response = asyncio.run(agent.run("How many wins did BOS have?"))

    assert "at least one step" in llm.prompts[1][-1].content
    assert [c["tool_name"] for c in response.tool_calls] == ["get_wins"]


def test_executor_answer_that_is_plain_json_is_retried_as_no_tool_call():
    llm = ScriptedChatModel(responses=[
        plan(("get_wins", "wins of BOS")),
        AIMessage(content="42"),  # valid JSON, but not a tool call
        tool_call("get_wins", {"team_id": "BOS"}, "a"),
        AIMessage(content="42 wins."),
    ], prompts=[])
    agent = PlanExecuteAgent(llm=llm, tools=make_tools())

    response = asyncio.run(agent.run("How many wins did BOS have?"))

    assert [c["tool_name"] for c in response.tool_calls] == ["get_wins"]
    assert "step 1: executor made no tool call" in response.metadata["notes"]
    assert not any(note.startswith("executor error") for note in response.metadata["notes"])
