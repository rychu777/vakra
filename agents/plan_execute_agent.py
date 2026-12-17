"""Planner + executor agent.

The baseline ReAct agent decides on every step what to do next, with the whole tool catalog bound.
Small local models (e.g. qwen2.5:7b) lose track in longer chains and run into the iteration limit.
This agent splits the work into three roles that all use the same chat model:

1. Planner: one call that sees the question, the tool catalog (name, parameters, description),
   the tool usage policy and, in capability 1, the initial data table. It returns a short JSON plan,
   one tool per step.
2. Executor: one call per step with only that step's tool bound. It sees the question, the plan and
   the results so far, and fills in the arguments (values from the question, handles or values from
   earlier results). A tool error is shown to it and it retries the step. If a step still fails,
   the planner rewrites the rest of the plan once.
3. Answerer: one call without tools that writes the final answer from the tool results.

If the planner returns no usable plan, the agent falls back to the ReAct agent it inherits from.
It is a loop (see agents/registry.py): modules and the tool shortlist limit its tools per item
through allowed_tools, and the planner, the executor and the fallback see only those.
"""
import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agents.agent_interface import AgentResponse, LangGraphReActAgent, Message
from benchmark.runner_helpers import is_tool_error

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOOL_CALLS = 10
# Tool results can be long (rows, retrieved documents); prompts get at most this many characters of each.
MAX_RESULT_CHARS = 3000
MAX_DESCRIPTION_CHARS = 300
# Earlier turns in capability 4 carry their answers, some of them over 100k characters of rows.
MAX_HISTORY_MESSAGE_CHARS = 1500
# Output token limits: a small model constrained to JSON can otherwise generate until the item times out.
PLANNER_MAX_TOKENS = 1024
EXECUTOR_MAX_TOKENS = 512
ANSWER_MAX_TOKENS = 512

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "purpose": {"type": "string"},
                    "input": {"type": "integer"},
                },
                "required": ["tool", "purpose"],
            },
        },
    },
    "required": ["steps"],
}

PLANNER_PROMPT = """You are the planner of an agent that answers questions with tools.
Write the plan of tool calls that answers the user's latest question.

Rules:
- Each step calls exactly one tool from the tool list below. Use the exact tool name.
- In "purpose", say what the step does and which argument values it uses: values from the question,
  or results of earlier steps (e.g. "the team id returned by step 1").
- Use as few steps as possible. Most questions need one to three steps.
- Pick the tool whose name and description match the question most specifically.
- If the question describes a value indirectly (e.g. "the worst rated brand", "the customer with the most
  reviews", "the team that won in 2010"), first add a step that finds this value, then use it in a later step.
- If the question can be answered from the conversation alone, without any tool, return an empty list of steps.
- Never use a tool that the tool usage policy forbids.
{data_rules}
Answer only with JSON of the form {{"steps": [{{"tool": "<tool name>", "purpose": "<what it does>"{input_field}}}]}}.
"""

HANDLE_RULES = """- The tools work on data tables kept on the server and referenced by handles. Each step that
  returns a table returns a new handle that later steps work on.
- For each step, set "input" to the step whose output table it works on: 0 for the initial data table
  described below, or the number of an earlier step (steps are numbered from 1).
- Chain the steps: e.g. filter or select rows (one step per condition), then sort, aggregate or count,
  so that the last step yields exactly the value the question asks for. Tool results show only the first
  3 values of each column, so the plan must narrow the table down or compute the value.
- Use column names exactly as listed for the initial data table.
"""

EXECUTOR_PROMPT = """You execute one step of a plan by calling the given tool.
Choose the argument values carefully:
- take literal values (names, ids, dates, numbers) from the question, keeping their exact spelling;
- if the tool description or an earlier result shows the format of a value (e.g. a date like 2018/8/1,
  an airport code instead of a city name), convert the value to that format;
- take values found by earlier steps exactly as the results show them;
- never invent values: if a value is not in the question or in the results, leave the argument out;
- only fill in the optional arguments that the question asks for.
Call the tool now. Do not answer the question yourself."""

ANSWER_PROMPT = """You write the final answer to the user's latest question from the results of the tool calls.
- Base the answer only on the tool results (and on the conversation for references to earlier turns).
- Give the answer directly and concisely: the value(s) asked for, in one or two sentences.
- If a result lists several values that answer the question, give all of them.
- If the tools did not return the information, say so briefly instead of guessing."""

EXAMPLES_HEADER = """Examples of similar questions with correct plans. They come from other questions, sometimes on
other data: copy their way of planning and the format of the argument values, but take tool names, column
names and values for your plan from the tool list, the current data and the latest question.

"""

PLAN_REPAIR_NOTE = """These tools in your plan do not exist: {unknown}.
Write the plan again using only tool names copied exactly from the tool list."""

EMPTY_PLAN_NOTE = """There is no earlier conversation, so the question can only be answered with tools.
Write a plan with at least one step, using the tool that matches the question best."""

REPLAN_NOTE = """Step {step} failed: calling {tool} did not work ({error}).
Write the remaining steps of the plan again, starting with the step that replaces the failed one.
Do not repeat steps that already succeeded; their results are listed above."""


@dataclass
class PlanStep:
    tool: str
    purpose: str
    input: Optional[int] = None  # capability 1: 0 = initial data table, k = output table of step k


@dataclass
class ExecutedStep:
    tool: str
    arguments: dict
    result: str
    ok: bool


@dataclass
class RunState:
    """What the agent did for one query; turned into the AgentResponse."""
    executed: List[ExecutedStep] = field(default_factory=list)
    examples: str = ""  # few-shot block for the planner
    handles: dict = field(default_factory=dict)  # capability 1: plan step number -> its output handle
    trajectory: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [truncated, {len(text) - limit} more characters]"


def is_empty_result(result: str) -> bool:
    """Whether a tool result holds no data: an empty list/object, or an object whose values are all empty."""
    text = result.strip()
    if text in {"", "No result", "null", "None"}:
        return True
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    if isinstance(parsed, dict) and parsed.get("handle") and parsed.get("num_records") == 0:
        return True  # capability 1: a data table without rows

    def empty(value: Any) -> bool:
        if value is None or value == "" or value == [] or value == {}:
            return True
        if isinstance(value, list):
            return all(empty(item) for item in value)
        if isinstance(value, dict):
            return all(empty(item) for item in value.values())
        return False

    return empty(parsed)


def extract_json_object(text: str) -> Optional[dict]:
    """The first JSON object in a model's text output (bare, or in a ```json block)."""
    if not text:
        return None
    candidates = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL) + [text]
    for candidate in candidates:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            continue
        try:
            parsed = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class PlanExecuteAgent(LangGraphReActAgent):
    """Planner + executor agent; see the module docstring."""

    def __init__(
        self,
        llm: BaseChatModel,
        tools: List[StructuredTool] | None = None,
        initial_data_handle: str | None = None,
        max_iterations: int | None = None,
        max_step_retries: int = 1,
        max_replans: int = 1,
        example_store=None,
        num_examples: int = 3,
        **kwargs,
    ):
        super().__init__(
            llm=llm,
            tools=tools,
            initial_data_handle=initial_data_handle,
            max_iterations=max_iterations,
            **kwargs,
        )
        self._max_tool_calls = max_iterations or DEFAULT_MAX_TOOL_CALLS
        self._max_step_retries = max_step_retries
        self._max_replans = max_replans
        self._example_store = example_store  # agents.components.example_store.ExampleStore, or None
        self._num_examples = num_examples

    # ------------------------------------------------------------------ prompts

    @staticmethod
    def _tool_signature(tool: StructuredTool) -> str:
        schema = tool.args_schema.model_json_schema() if tool.args_schema is not None else {}
        required = set(schema.get("required", []))
        parameters = []
        for name, spec in (schema.get("properties") or {}).items():
            if name in {"args", "kwargs", "config"}:
                continue
            type_name = spec.get("type") or "/".join(
                option.get("type", "?") for option in spec.get("anyOf", []) if isinstance(option, dict)
            ) or "any"
            parameters.append(f"{name}{'' if name in required else '?'}: {type_name}")
        description = " ".join((tool.description or "").split())
        return f"- {tool.name}({', '.join(parameters)}): {truncate(description, MAX_DESCRIPTION_CHARS)}"

    def _data_description(self) -> str:
        """Capability 1: the initial data table, with all columns and their first values."""
        if self._initial_data_handle is None:
            return ""
        lines = [f'Initial data table: handle "{self._initial_data_handle}"']
        peek = self._initial_data_peek or {}
        if peek:
            lines.append(f"Number of rows: {peek.get('num_records', '?')}")
            lines.append("Columns (name, type, first values):")
            for column in peek.get("key_details", []):
                lines.append(f"- {column.get('name')} ({column.get('dtype')}): {column.get('first_3_values')}")
        return "\n".join(lines)

    @staticmethod
    def _conversation_text(history: List[Message], question: str) -> str:
        lines = []
        if history:
            lines.append("Conversation so far:")
            for message in history:
                lines.append(f"{message.role.upper()}: {truncate(str(message.content), MAX_HISTORY_MESSAGE_CHARS)}")
            lines.append("")
        lines.append(f"Latest question: {question}")
        return "\n".join(lines)

    @staticmethod
    def _results_text(executed: List[ExecutedStep]) -> str:
        if not executed:
            return "No tool has been called yet."
        lines = ["Results of the tool calls so far:"]
        for number, step in enumerate(executed, start=1):
            status = "" if step.ok else " [FAILED]"
            lines.append(
                f"{number}. {step.tool}({json.dumps(step.arguments, ensure_ascii=False)}){status}\n"
                f"   -> {truncate(step.result)}"
            )
        return "\n".join(lines)

    def _context_block(self, history: List[Message], question: str, policy: str) -> str:
        parts = [self._conversation_text(history, question)]
        if policy:
            parts.append(f"Tool usage policy (must be followed): {policy}")
        data = self._data_description()
        if data:
            parts.append(data)
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ model calls

    def _ollama_options(self, max_tokens: int) -> Optional[dict]:
        """Ollama options with an output limit; None for other providers.

        Passing options replaces all of ChatOllama's own, so the model's settings are copied
        (a different num_ctx would make Ollama reload the model).
        """
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            return None
        if not isinstance(self._llm, ChatOllama):
            return None
        settings = {name: getattr(self._llm, name) for name in (
            "mirostat", "mirostat_eta", "mirostat_tau", "num_ctx", "num_gpu", "num_thread", "repeat_last_n",
            "repeat_penalty", "temperature", "seed", "stop", "tfs_z", "top_k", "top_p")}
        options = {name: value for name, value in settings.items() if value is not None}
        options["num_predict"] = max_tokens
        return options

    def _limited(self, model, max_tokens: int, **extra):
        options = self._ollama_options(max_tokens)
        if options is None:
            return model.bind(**extra) if extra else model
        return model.bind(options=options, **extra)

    def _structured_llm(self):
        """The model constrained to the plan schema where the provider supports it (Ollama)."""
        if self._ollama_options(PLANNER_MAX_TOKENS) is None:
            return self._llm
        return self._limited(self._llm, PLANNER_MAX_TOKENS, format=PLAN_SCHEMA)

    def _resolve_tool(self, name: str, tools: List[StructuredTool]) -> Optional[StructuredTool]:
        by_name = {tool.name: tool for tool in tools}
        if name in by_name:
            return by_name[name]
        lowered = {tool.name.lower(): tool for tool in tools}
        if name.lower() in lowered:
            return lowered[name.lower()]
        close = difflib.get_close_matches(name, list(by_name), n=1, cutoff=0.75)
        return by_name[close[0]] if close else None

    @staticmethod
    def _tool_schema(tool: StructuredTool) -> dict:
        return tool.args_schema.model_json_schema() if tool.args_schema is not None else {}

    def _input_handle(self, number: int, step: PlanStep, state: RunState) -> tuple[Optional[str], bool]:
        """Capability 1: the handle the step should work on, and whether the plan named it explicitly.

        The plan's "input" picks the initial table (0) or an earlier step's output; without it the step
        works on the output of the latest step that returned a table (a linear chain).
        """
        if self._initial_data_handle is None:
            return None, False
        if step.input == 0:
            return self._initial_data_handle, True
        if step.input is not None and step.input in state.handles and step.input < number:
            return state.handles[step.input], True
        earlier = [state.handles[k] for k in sorted(state.handles) if k < number]
        return (earlier[-1] if earlier else self._initial_data_handle), False

    def _clean_arguments(self, tool: StructuredTool, arguments: dict, handle: Optional[str],
                         handle_is_explicit: bool, state: RunState) -> dict:
        """Clean the executor's arguments; in capability 1 also set data_label.

        Drops None, arguments the tool does not have and empty strings for optional parameters, and unwraps
        values the model nested under their own name (e.g. {"aggregation_operation": {"aggregation_operation": "count"}}).
        """
        schema = self._tool_schema(tool)
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        cleaned = {}
        for key, value in arguments.items():
            if properties and key not in properties:
                continue
            if isinstance(value, dict) and key in value and properties.get(key, {}).get("type") != "object":
                value = value[key]
            if value is None or (value == "" and key not in required):
                continue
            cleaned[key] = value
        parameters = set(properties)
        if handle is not None and "data_label" in parameters:
            chosen = cleaned.get("data_label")
            known_handles = set(state.handles.values()) | {self._initial_data_handle}
            # Small models tend to reuse the initial handle instead of continuing the chain.
            if handle_is_explicit or chosen not in known_handles or chosen == self._initial_data_handle:
                cleaned["data_label"] = handle
        return cleaned

    async def _plan(self, context: str, tools: List[StructuredTool], state: RunState,
                    replan_note: str = "", needs_tools: bool = False) -> Optional[List[PlanStep]]:
        """Ask the planner for a plan. None when its output is not a usable plan."""
        uses_handles = self._initial_data_handle is not None
        system = PLANNER_PROMPT.format(
            data_rules=HANDLE_RULES if uses_handles else "",
            input_field=', "input": <0 or step number>' if uses_handles else "",
        )
        catalog = "Tools:\n" + "\n".join(self._tool_signature(tool) for tool in tools)
        human = f"{catalog}\n\n{state.examples}{context}"
        if replan_note:
            human += f"\n\n{self._results_text(state.executed)}\n\n{replan_note}"
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        steps = await self._request_plan(messages, state)
        unknown = sorted({s.tool for s in steps or [] if self._resolve_tool(s.tool, tools) is None})
        if unknown:
            state.notes.append(f"plan repair: unknown tools {unknown}")
            messages += [AIMessage(content=state.trajectory[-1]["content"][len("PLAN: "):]),
                         HumanMessage(content=PLAN_REPAIR_NOTE.format(unknown=", ".join(unknown)))]
            repaired = await self._request_plan(messages, state)
            if repaired is not None:
                steps = repaired
        if steps == [] and needs_tools and not replan_note:
            state.notes.append("plan repair: empty plan for a question without conversation")
            messages += [AIMessage(content=state.trajectory[-1]["content"][len("PLAN: "):]),
                         HumanMessage(content=EMPTY_PLAN_NOTE)]
            repaired = await self._request_plan(messages, state)
            if repaired:
                steps = repaired
        return steps

    async def _request_plan(self, messages: list, state: RunState) -> Optional[List[PlanStep]]:
        response = await self._structured_llm().ainvoke(messages)
        content = response.content if isinstance(response.content, str) else str(response.content)
        state.trajectory.append({"type": "AIMessage", "content": f"PLAN: {content}"})

        parsed = extract_json_object(content)
        if parsed is None or not isinstance(parsed.get("steps"), list):
            state.notes.append("planner output is not a plan")
            return None
        steps = []
        for raw_step in parsed["steps"]:
            if not isinstance(raw_step, dict) or not raw_step.get("tool"):
                continue
            source = raw_step.get("input")
            steps.append(PlanStep(
                tool=str(raw_step["tool"]),
                purpose=str(raw_step.get("purpose", "")),
                input=source if isinstance(source, int) and not isinstance(source, bool) else None,
            ))
        return steps[: self._max_tool_calls]

    async def _call_tool(self, tool: StructuredTool, arguments: dict, call_id: str, state: RunState) -> ExecutedStep:
        state.trajectory.append({
            "type": "AIMessage",
            "content": "",
            "tool_calls": [{"id": call_id, "name": tool.name, "args": arguments}],
        })
        try:
            result = str(await tool.ainvoke(arguments))
        except Exception as error:  # validation errors and tool failures are shown to the executor
            result = f"Error: {type(error).__name__}: {error}"
        state.trajectory.append({
            "type": "ToolMessage",
            "content": result,
            "tool_name": tool.name,
            "tool_call_id": call_id,
            "result": result,
        })
        step = ExecutedStep(tool=tool.name, arguments=arguments, result=result, ok=not is_tool_error(result))
        state.executed.append(step)
        return step

    async def _execute_step(self, number: int, step: PlanStep, plan: List[PlanStep], context: str,
                            tools: List[StructuredTool], state: RunState) -> Optional[ExecutedStep]:
        """Let the executor call the step's tool; retry with the error shown. None if no call was made."""
        planned_tool = self._resolve_tool(step.tool, tools)
        bound_tools = [planned_tool] if planned_tool else tools
        tool_map = {tool.name: tool for tool in bound_tools}
        plan_text = "\n".join(f"{index}. {s.tool}: {s.purpose}" for index, s in enumerate(plan, start=1))
        tool_hint = (f"Call the tool `{planned_tool.name}`." if planned_tool
                     else f"The planned tool `{step.tool}` does not exist; call the tool that fits this step best.")
        handle, handle_is_explicit = self._input_handle(number, step, state)
        if handle is not None:
            tool_hint += f' It works on the data table with handle "{handle}" (pass it as data_label).'
        messages = [
            SystemMessage(content=EXECUTOR_PROMPT),
            HumanMessage(content=(
                f"{context}\n\nPlan:\n{plan_text}\n\n{self._results_text(state.executed)}\n\n"
                f"Now execute step {number}: {step.purpose}\n{tool_hint}"
            )),
        ]
        model = self._limited(self._llm.bind_tools(bound_tools), EXECUTOR_MAX_TOKENS)
        last_step: Optional[ExecutedStep] = None
        retried_empty = False

        for attempt in range(self._max_step_retries + 1):
            if len(state.executed) >= self._max_tool_calls:
                state.notes.append("tool call budget exhausted")
                break
            response = await model.ainvoke(messages)
            calls = [(c.get("name"), c.get("args") or {}, c.get("id") or f"call_{number}_{attempt}")
                     for c in (response.tool_calls or [])]
            if not calls:
                parsed = self._parse_json_tool_call(response.content if isinstance(response.content, str) else "")
                if parsed:
                    calls = [(parsed["name"], parsed.get("arguments") or {}, f"call_{number}_{attempt}")]
            if not calls:
                state.notes.append(f"step {number}: executor made no tool call")
                messages += [response, HumanMessage(content=f"You must call a tool now. {tool_hint}")]
                continue

            name, arguments, call_id = calls[0]
            tool = tool_map.get(name) or self._resolve_tool(name, bound_tools) or planned_tool
            if tool is None:
                state.notes.append(f"step {number}: executor called unknown tool {name}")
                messages += [response, HumanMessage(content=f"The tool `{name}` does not exist. {tool_hint}")]
                continue
            arguments = self._clean_arguments(tool, arguments, handle, handle_is_explicit, state)
            last_step = await self._call_tool(tool, arguments, call_id, state)
            if last_step.ok and not (is_empty_result(last_step.result) and not retried_empty):
                return last_step
            if last_step.ok:
                # An empty result often means a misspelled value or a wrong code; allow one correction.
                retried_empty = True
                feedback = ("The tool returned no data. Check the argument values against the question and the "
                            "tool description (spelling, capitalization, codes, date formats) and call the tool "
                            "again with corrected values.")
            else:
                feedback = "The tool call failed. Read the error, fix the arguments and call the tool again."
            messages += [
                AIMessage(content="", tool_calls=[{"id": call_id, "name": tool.name, "args": arguments}]),
                ToolMessage(content=truncate(last_step.result), tool_call_id=call_id),
                HumanMessage(content=feedback),
            ]
        return last_step

    async def _answer(self, context: str, state: RunState) -> str:
        human = f"{context}\n\n{self._results_text(state.executed)}\n\nWrite the final answer to the latest question."
        answerer = self._limited(self._llm, ANSWER_MAX_TOKENS)
        response = await answerer.ainvoke([SystemMessage(content=ANSWER_PROMPT), HumanMessage(content=human)])
        answer = response.content if isinstance(response.content, str) else str(response.content)
        state.trajectory.append({"type": "AIMessage", "content": answer})
        return answer

    # ------------------------------------------------------------------ main loop

    async def run(
        self,
        input: Union[str, List[Message]],
        additional_instructions: str | None = None,
        allowed_tools: List[StructuredTool] | None = None,
    ) -> AgentResponse:
        if isinstance(input, str):
            history, question = [], input
        else:
            last_user = max((i for i, m in enumerate(input) if m.role == "user"), default=None)
            question = input[last_user].content if last_user is not None else ""
            history = list(input[:last_user]) if last_user is not None else list(input)
        policy = (additional_instructions or "").strip()

        tools = self._tools if allowed_tools is None else allowed_tools
        context = self._context_block(history, question, policy)
        state = RunState()
        state.trajectory.append({"type": "HumanMessage", "content": question})
        if self._example_store is not None:
            examples = self._example_store.select(question, [t.name for t in self._tools], self._num_examples)
            if examples:
                state.examples = EXAMPLES_HEADER + "\n\n".join(e.text for e in examples) + "\n\n"
                state.trajectory.append({"type": "AIMessage",
                                         "content": "FEW-SHOT: " + ", ".join(e.uuid for e in examples)})

        try:
            plan = await self._plan(context, tools, state, needs_tools=not history)
        except Exception as error:
            logger.warning("planner failed: %s", error)
            state.notes.append(f"planner error: {type(error).__name__}: {error}")
            plan = None

        if plan is None:
            logger.info("run: no usable plan, falling back to ReAct")
            if not isinstance(input, str):
                input = [Message(role=m.role, content=truncate(str(m.content), MAX_HISTORY_MESSAGE_CHARS))
                         for m in history] + list(input[len(history):])
            response = await super().run(input, additional_instructions=additional_instructions,
                                         allowed_tools=allowed_tools)
            response.trajectory = state.trajectory + response.trajectory
            response.metadata = {**response.metadata, "mode": "react_fallback", "notes": state.notes}
            return response

        replans = 0
        number = 0
        try:
            while number < len(plan) and len(state.executed) < self._max_tool_calls:
                step = plan[number]
                outcome = await self._execute_step(number + 1, step, plan, context, tools, state)
                if outcome is not None and outcome.ok:
                    output_handle = (extract_json_object(outcome.result) or {}).get("handle")
                    if isinstance(output_handle, str):
                        state.handles[number + 1] = output_handle
                    number += 1
                    continue
                if replans >= self._max_replans:
                    number += 1
                    continue
                replans += 1
                error = truncate(outcome.result, 500) if outcome else "no tool call was made"
                note = REPLAN_NOTE.format(step=number + 1, tool=step.tool, error=error)
                new_steps = await self._plan(context, tools, state, replan_note=note)
                if new_steps:
                    plan = plan[:number] + new_steps
                else:
                    number += 1
        except Exception as error:  # keep the tool calls made so far and still answer
            logger.warning("executor failed: %s", error)
            state.notes.append(f"executor error: {type(error).__name__}: {error}")

        answer = await self._answer(context, state)
        return AgentResponse(
            content=answer,
            tool_calls=[{"tool_name": s.tool, "arguments": s.arguments, "result": s.result} for s in state.executed],
            messages=[Message(role="user", content=question), Message(role="assistant", content=answer)],
            metadata={
                "mode": "plan_execute",
                "plan": [{"tool": s.tool, "purpose": s.purpose} for s in plan],
                "replans": replans,
                "notes": state.notes,
            },
            trajectory=state.trajectory,
            all_tools=[t.name for t in self._tools],
            shortlisted_tools=[t.name for t in tools],
        )
