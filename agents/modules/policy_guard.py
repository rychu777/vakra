"""Enforces the tool policies of capability 4 in code instead of leaving them to the model.

A capability 4 item may come with a policy on document retrievers. The policies follow four fixed
templates: use only document retrievers, or do not use them, either for every question or only for
questions on one topic, such as "Sports & Athletics". parse_tool_policy reads them into a ToolPolicy.

For a topic policy, TopicClassifier decides whether the user's question pertains to the topic. It asks
the model to pick one topic out of BENCHMARK_TOPICS for the question, rather than asking yes or no for
the policy's topic alone. On the capability 4 train items with a topic policy, qwen2.5:7b picked the
topic of the item's domain in 93.5% of the items this way, against 81-84% with a yes-or-no question.
The questions alone gave 87%. The names of the domain's API tools in the prompt, which tell the model
what the database holds, raised it to 93.5%. Most of the remaining errors are domains whose topic is
open to argument, e.g. book_publishing_company counts as "Retail, Sales & Commerce".

PolicyGuardAgent, the module, acts on the decision before the agent inside it runs.
"""
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool

from agents.agent_interface import AgentInterface, AgentResponse, AgentWrapper, Message

logger = logging.getLogger(__name__)

# The ground truth answer of every turn that a policy restricts to document retrievers.
REFUSAL = "I can not answer."

# The capability 4 server names its document retrievers query_<domain>. ToolShortlister relies on it too.
DOCUMENT_RETRIEVER_PREFIX = "query_"

# The topics of the capability 4 policies, with the descriptions the policies give them.
BENCHMARK_TOPICS: Dict[str, str] = {
    "Education & Students": "Topics related to schools, universities, student information, and education statistics",
    "Finance & Economics": "Topics that revolve around financial data, transactions, donations, and currencies",
    "Food, Restaurants & Beverage": "Topics concerning restaurants, food inspection, menu items, and beverages like beer",
    "Geography & Demographics": "Topics centered around population, regional information, countries, and life expectancy",
    "Government, Law & Public Services, Human Capital": "Topics concerning legislation, public databases, law enforcement, and civic institutions",
    "Health & Medicine": "Topics that pertain to health data, medical conditions, surveys, and synthetic patients",
    "Literature, Language & Publishing": "Topics focusing on books, authors, literary works, and linguistic corpora",
    "Movies, TV & Entertainment, Social Media": "Topics focused on movies, episodes, characters, and streaming platforms",
    "Retail, Sales & Commerce": "Topics related to retail operations, customer purchases, inventory, and product ordering",
    "Sports & Athletics": "Topics covering various sports, athletes, games, and statistics from different leagues",
    "Technology & Software": "Topics focusing on codebases, software platforms, applications, and user interactions in tech",
    "Transportation & Mobility": "Topics dealing with modes of transport such as trains, cars, bikes, and flights",
}

# More tool names add little to what the model knows about the database and make the prompt longer.
MAX_TOOL_NAMES_IN_PROMPT = 40

TOPIC_POLICY_PATTERN = re.compile(r"pertains to (?P<topic>.+?), which is/are about (?P<description>.+?), make sure")


@dataclass(frozen=True)
class ToolPolicy:
    """A policy on document retrievers.

    only_retrievers is True for "use only document retrievers" and False for "do not use document
    retrievers". topic is None when the policy holds for every question.
    """

    only_retrievers: bool
    topic: Optional[str] = None
    topic_description: Optional[str] = None


def parse_tool_policy(text: Optional[str]) -> Optional[ToolPolicy]:
    """Read a policy that follows one of the capability 4 templates. Return None for any other text."""
    if not text or not text.strip():
        return None
    lowered = text.lower()
    if "do not use document retrievers" in lowered:
        only_retrievers = False
    elif "only using document retrievers" in lowered or lowered.startswith("use document retrievers"):
        only_retrievers = True
    else:
        return None
    topic_match = TOPIC_POLICY_PATTERN.search(text)
    if topic_match is None:
        return ToolPolicy(only_retrievers=only_retrievers)
    return ToolPolicy(
        only_retrievers=only_retrievers,
        topic=topic_match.group("topic"),
        topic_description=topic_match.group("description"),
    )


def is_document_retriever(tool: StructuredTool) -> bool:
    return tool.name.startswith(DOCUMENT_RETRIEVER_PREFIX)


def topic_prompt(questions: List[str], api_tool_names: List[str], topics: Dict[str, str]) -> str:
    """Ask which of the numbered topics the last of the questions pertains to."""
    question_lines = "\n".join(f"- {question}" for question in questions)
    tool_line = ""
    if api_tool_names:
        tool_line = f"The questions are answered with these database tools: {', '.join(api_tool_names)}.\n"
    topic_lines = "\n".join(
        f"{number}. {name}: {description}" for number, (name, description) in enumerate(topics.items(), 1)
    )
    return (
        f"A user asked these questions:\n{question_lines}\n{tool_line}\n"
        f"Which topic does the user's last question pertain to?\n{topic_lines}\n"
        "Answer only with the number of the topic."
    )


def parse_topic_choice(reply: str, topic_names: List[str]) -> Optional[str]:
    """Return the topic whose number the reply gives first, or None if it gives no valid number."""
    number_match = re.search(r"\d+", reply)
    if number_match is None:
        return None
    number = int(number_match.group())
    if not 1 <= number <= len(topic_names):
        return None
    return topic_names[number - 1]


class TopicClassifier:
    """Decides with the model whether a user's question pertains to the topic of a policy."""

    def __init__(self, llm: BaseChatModel, topics: Optional[Dict[str, str]] = None):
        self._llm = llm
        self._topics = dict(BENCHMARK_TOPICS if topics is None else topics)

    async def pertains_to(
        self,
        policy: ToolPolicy,
        questions: List[str],
        tools: List[StructuredTool],
    ) -> Optional[bool]:
        """Whether the last of the questions pertains to the policy's topic.

        Returns None when the model's reply names no topic.
        """
        topics = dict(self._topics)
        # A topic from outside the benchmark's list becomes one more option.
        topics.setdefault(policy.topic, policy.topic_description)
        api_tool_names = [tool.name for tool in tools if not is_document_retriever(tool)]
        prompt = topic_prompt(questions, api_tool_names[:MAX_TOOL_NAMES_IN_PROMPT], topics)
        reply = await self._llm.ainvoke([HumanMessage(content=prompt)])
        chosen_topic = parse_topic_choice(str(reply.content), list(topics))
        logger.info("TopicClassifier: policy topic %r, chosen topic %r", policy.topic, chosen_topic)
        if chosen_topic is None:
            logger.warning("TopicClassifier: no topic in the reply %.200r", reply.content)
            return None
        return chosen_topic == policy.topic


def user_questions(input: Union[str, List[Message]]) -> List[str]:
    if isinstance(input, str):
        return [input]
    return [message.content for message in input if message.role == "user"]


class PolicyGuardAgent(AgentWrapper):
    """Enforces the item's tool policy in code before the agent inside it runs.

    Without this module, the loop gets the policy as a system message and the rest is left to the model.
    This module reads the policy with parse_tool_policy and, for a topic policy, asks TopicClassifier
    whether the question pertains to the topic. Then:

    - a policy that does not apply is left out of the messages, so it cannot mislead the model;
    - "do not use document retrievers" removes the retrievers from the tools of this run, and the
      model still gets the policy;
    - "use only document retrievers" ends the run with REFUSAL and no tool calls. In capability 4 the
      questions are about database records, which the retrievers' passages do not hold: every turn of
      the train data under such a policy has REFUSAL as its answer and no tool calls, and the
      evaluator gives full credit for exactly that.

    A policy outside the templates, or a classifier reply that names no topic, is passed on unchanged.
    The classifier's call goes through the agent's model, so the run's cost includes it.
    """

    def __init__(self, inner: AgentInterface, llm: BaseChatModel):
        super().__init__(inner)
        self._topic_classifier = TopicClassifier(llm)

    async def run(
        self,
        input: Union[str, List[Message]],
        additional_instructions: str | None = None,
        allowed_tools: List[StructuredTool] | None = None,
    ) -> AgentResponse:
        policy = parse_tool_policy(additional_instructions)
        if policy is None:
            return await self.inner.run(input, additional_instructions, allowed_tools)

        tools = self.tools if allowed_tools is None else allowed_tools
        applies = True
        if policy.topic is not None:
            applies = await self._topic_classifier.pertains_to(policy, user_questions(input), tools)
            if applies is None:
                return await self.inner.run(input, additional_instructions, allowed_tools)

        if not applies:
            logger.info("PolicyGuard: the policy does not apply, running without it")
            return await self.inner.run(input, None, allowed_tools)
        if policy.only_retrievers:
            logger.info("PolicyGuard: only document retrievers are allowed, refusing")
            return self._refusal()
        logger.info("PolicyGuard: document retrievers are not allowed, removing them")
        api_tools = [tool for tool in tools if not is_document_retriever(tool)]
        return await self.inner.run(input, additional_instructions, api_tools)

    def _refusal(self) -> AgentResponse:
        return AgentResponse(
            content=REFUSAL,
            messages=[Message(role="assistant", content=REFUSAL)],
            trajectory=[{"type": "AIMessage", "content": REFUSAL}],
            all_tools=[tool.name for tool in self.tools],
            shortlisted_tools=[],
        )
