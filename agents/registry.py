"""Agent variants that benchmark_runner.py can run, selected with --agent.

A variant is a builder that creates the agent for one domain of one capability. To add a variant:

1. Implement the agent in agents/. In capability 1 the runner sets the initial data handle on the
   agent, so there it has to be a LangGraphReActAgent or a subclass of it. A variant that changes
   only some capabilities can return build_react_agent(...) for the others.
2. Write a builder with the same parameters as build_react_agent.
3. Add it to AGENT_VARIANTS under a short name, e.g. "policy_guard".

Then run it as a new experiment: run_experiment.py --name <experiment> --agent <variant> ...
The variant name is stored in the experiment's config.json.
"""
from typing import Callable, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import StructuredTool

from agents.agent_interface import AgentInterface, LangGraphReActAgent
from agents.plan_execute_agent import PlanExecuteAgent

AgentBuilder = Callable[..., AgentInterface]


def build_react_agent(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """The organizers' LangGraph ReAct agent, our baseline."""
    agent_arguments = dict(llm=llm, tools=tools, top_k_tools=top_k_tools)
    if max_iterations is not None:
        agent_arguments["max_iterations"] = max_iterations
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return LangGraphReActAgent(**agent_arguments)

def build_plan_execute_agent(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """Planner + executor (agents/plan_execute_agent.py) in every capability."""
    agent_arguments = dict(llm=llm, tools=tools, top_k_tools=top_k_tools, max_iterations=max_iterations)
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return PlanExecuteAgent(**agent_arguments)


def build_plan_execute_fewshot_agent(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """plan_execute with few-shot plans from the train split (agents/components/example_store.py)."""
    from agents.components.example_store import example_store_for

    agent_arguments = dict(llm=llm, tools=tools, top_k_tools=top_k_tools, max_iterations=max_iterations,
                           example_store=example_store_for(capability_id))
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return PlanExecuteAgent(**agent_arguments)


def build_hybrid_reranker_agent(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    if capability_id not in (1, 2, 3):
        return build_react_agent(llm, tools, capability_id, top_k_tools, max_iterations)

    from agents.components.hybrid_shortlister import HybridToolShortlister

    return LangGraphReActAgent(
        llm=llm,
        tools=tools,
        top_k_tools=top_k_tools,
        initial_data_handle="placeholder" if capability_id == 1 else None,
        max_iterations=max_iterations,
        shortlister_factory=HybridToolShortlister,
    )


DEFAULT_AGENT_VARIANT = "react"

AGENT_VARIANTS: Dict[str, AgentBuilder] = {
    DEFAULT_AGENT_VARIANT: build_react_agent,
    "plan_execute": build_plan_execute_agent,
    "plan_execute_fewshot": build_plan_execute_fewshot_agent,
    "hybrid_reranker": build_hybrid_reranker_agent,
}


def build_agent(
    variant: str,
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """Build the agent of a registered variant for one domain."""
    builder = AGENT_VARIANTS[variant]
    return builder(
        llm=llm,
        tools=tools,
        capability_id=capability_id,
        top_k_tools=top_k_tools,
        max_iterations=max_iterations,
    )
