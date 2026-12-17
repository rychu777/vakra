"""How benchmark_runner.py builds the agent for one domain from a loop, modules and a tool shortlist.

An agent setup has three parts, each chosen with runner flags:

- the loop (--agent): the agent that calls the tools and answers, e.g. "react" or "plan_execute";
- modules (--modules): steps around the loop that change what it gets, e.g. a policy guard;
- the tool shortlist (--top-k-tools, --shortlister): picks the tools the loop sees for an item.

For an item, the modules act first, in the order of MODULES, then the shortlist picks from the tools
the modules left, then the loop runs. A module acts only in the capabilities it lists. Any loop works
with any modules and any shortlister.

To add a loop, write a builder with the parameters of build_react_loop and add it to LOOPS. The loop
implements AgentInterface, including allowed_tools, which the modules and the shortlist rely on. In
capability 1 it also implements set_initial_data.

To add a module, write an AgentWrapper subclass and add a Module to MODULES. Its run calls
self.inner.run, usually with changed arguments, or answers without it.

To add a shortlister, add a class with the Shortlister methods (agents/modules/shortlist.py) to SHORTLISTERS.
A class attribute max_top_k caps the --top-k-tools it accepts.

The setup is stored in the experiment's config.json, so each setup is its own experiment.
"""
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import StructuredTool

from agents.agent_interface import AgentInterface, LangGraphReActAgent
from agents.components.hybrid_shortlister import HybridToolShortlister
from agents.components.tool_shortlister import ToolShortlister
from agents.modules.policy_guard import PolicyGuardAgent
from agents.modules.shortlist import Shortlister, ShortlistAgent
from agents.plan_execute_agent import PlanExecuteAgent

ALL_CAPABILITIES = frozenset({1, 2, 3, 4})


def build_react_loop(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """The organizers' LangGraph ReAct agent, our baseline."""
    agent_arguments = dict(llm=llm, tools=tools)
    if max_iterations is not None:
        agent_arguments["max_iterations"] = max_iterations
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return LangGraphReActAgent(**agent_arguments)


def build_plan_execute_loop(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """Planner + executor (agents/plan_execute_agent.py)."""
    agent_arguments = dict(llm=llm, tools=tools, max_iterations=max_iterations)
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return PlanExecuteAgent(**agent_arguments)


def build_plan_execute_fewshot_loop(
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
    max_iterations: Optional[int] = None,
) -> AgentInterface:
    """plan_execute with few-shot plans from the train split (agents/components/example_store.py)."""
    from agents.components.example_store import example_store_for

    agent_arguments = dict(llm=llm, tools=tools, max_iterations=max_iterations,
                           example_store=example_store_for(capability_id))
    if capability_id == 1:
        agent_arguments["initial_data_handle"] = "placeholder"
    return PlanExecuteAgent(**agent_arguments)


@dataclass(frozen=True)
class Module:
    """A step around the loop. wrap(agent, llm) returns the agent with the step added."""

    wrap: Callable[[AgentInterface, BaseChatModel], AgentInterface]
    capabilities: FrozenSet[int] = ALL_CAPABILITIES


DEFAULT_LOOP = "react"
DEFAULT_SHORTLISTER = "embedding"

LOOPS: Dict[str, Callable[..., AgentInterface]] = {
    DEFAULT_LOOP: build_react_loop,
    "plan_execute": build_plan_execute_loop,
    "plan_execute_fewshot": build_plan_execute_fewshot_loop,
}

SHORTLISTERS: Dict[str, Callable[..., Shortlister]] = {
    # The organizers' shortlister: cosine similarity of MiniLM embeddings, document retrievers always kept.
    DEFAULT_SHORTLISTER: ToolShortlister,
    # BM25 and MiniLM ranks fused, then up to 60 candidates reranked by Tool-Rank-4B on the CPU.
    "hybrid": HybridToolShortlister,
}

# In the order they act on an item.
MODULES: Dict[str, Module] = {
    # Enforces the item's policy on document retrievers; only capability 4 items have policies.
    "policy_guard": Module(wrap=PolicyGuardAgent, capabilities=frozenset({4})),
}


@dataclass(frozen=True)
class AgentSetup:
    """The parts of the agent. top_k_tools 0, or not fewer than the domain's tools, means no shortlist."""

    loop: str = DEFAULT_LOOP
    modules: Tuple[str, ...] = ()
    top_k_tools: int = 0
    shortlister: str = DEFAULT_SHORTLISTER
    max_iterations: Optional[int] = None

    def problems(self) -> List[str]:
        """Names that are not registered, and a shortlist size the shortlister does not accept."""
        problems = []
        if self.loop not in LOOPS:
            problems.append(f"unknown agent loop '{self.loop}'; registered: {', '.join(LOOPS)}")
        for module in self.modules:
            if module not in MODULES:
                problems.append(f"unknown module '{module}'; registered: {', '.join(MODULES) or 'none'}")
        if self.shortlister not in SHORTLISTERS:
            problems.append(f"unknown shortlister '{self.shortlister}'; registered: {', '.join(SHORTLISTERS)}")
        else:
            max_top_k = getattr(SHORTLISTERS[self.shortlister], "max_top_k", None)
            if max_top_k is not None and not 0 < self.top_k_tools <= max_top_k:
                problems.append(f"the {self.shortlister} shortlister needs --top-k-tools between 1 and {max_top_k}")
        return problems


def build_agent(
    setup: AgentSetup,
    llm: BaseChatModel,
    tools: List[StructuredTool],
    capability_id: int,
) -> AgentInterface:
    """Build the agent of a setup for one domain of one capability."""
    problems = setup.problems()
    if problems:
        raise ValueError("; ".join(problems))
    agent = LOOPS[setup.loop](llm=llm, tools=tools, capability_id=capability_id, max_iterations=setup.max_iterations)
    if 0 < setup.top_k_tools < len(tools):
        agent = ShortlistAgent(agent, SHORTLISTERS[setup.shortlister](top_k=setup.top_k_tools))
    # The module that acts first wraps all the others.
    for name, module in reversed(MODULES.items()):
        if name in setup.modules and capability_id in module.capabilities:
            agent = module.wrap(agent, llm)
    return agent
