"""Few-shot examples for the planner, retrieved from the train split.

The pool is every dialogue of data/train for one capability, except the items of the fixed dev split
(experiments/splits/dev.json, which contains dev_mini), so dev experiments never see their own items.
Each example is the last turn of a train dialogue with its reference tool calls, written as a plan in the
planner's JSON format; the purposes hold the exact reference arguments, which shows the planner both which
steps a question needs and in which format the argument values go (e.g. "2018/8/1", "COMICS").

An example is only used when all of its tools exist in the current domain. Tool names are mostly specific
to a domain, so in capabilities 2-4 this selects examples of the same domain, and in capability 1 examples
whose tool set matches. Among those, the examples with the most similar questions are used.
"""
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "data" / "train"
EXCLUDED_SPLIT = REPO_ROOT / "experiments" / "splits" / "dev.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CAPABILITY_DIRECTORIES = {
    1: "capability_1_bi_apis",
    2: "capability_2_dashboard_apis",
    3: "capability_3_multihop_reasoning",
    4: "capability_4_multiturn",
}
# Capability 1: the runner loads the data itself; the agent starts from its handle.
SKIPPED_TOOLS = {"initialize_active_data"}
MAX_RESPONSE_CHARS = 150
REFERENCE = re.compile(r"^\$([^.$]+)(?:\.[^$]*)?\$$")
# The capability 1 server shows the data arguments to the model under these names.
DATA_ARGUMENT_NAMES = {"data": "data_label", "data_1": "data_label_1", "data_2": "data_label_2"}


@dataclass
class Example:
    uuid: str
    question: str
    policy: str
    tools: frozenset
    text: str


def _calls(sequence) -> list:
    if isinstance(sequence, dict):
        return list(sequence.get("tool_call") or [])
    return [call for part in sequence or [] for call in part.get("tool_call") or []]


def _responses(sequence) -> list:
    if isinstance(sequence, dict):
        return list(sequence.get("tool_response") or [])
    return []


def format_example(question: str, policy: str, sequence, answer) -> Optional[tuple]:
    """The example's text and tool names; None for turns without tool calls."""
    calls = _calls(sequence)
    responses = _responses(sequence)
    show_responses = len(responses) == len(calls)
    step_of_label = {}
    steps = []
    for index, call in enumerate(calls):
        name = call.get("name", "")
        if name in SKIPPED_TOOLS:
            step_of_label[call.get("label")] = 0
            continue
        arguments = {}
        source = None
        for key, value in (call.get("arguments") or {}).items():
            match = REFERENCE.match(value) if isinstance(value, str) else None
            if match:
                step = step_of_label.get(match.group(1), 0)
                key = DATA_ARGUMENT_NAMES.get(key, key)
                arguments[key] = "<initial data table>" if step == 0 else f"<table from step {step}>"
                if source is None:
                    source = step
            else:
                arguments[key] = value
        step = {"tool": name, "purpose": "arguments: " + json.dumps(arguments, ensure_ascii=False)}
        if source is not None:
            step["input"] = source
        if show_responses:
            step["purpose"] += " -> returns " + json.dumps(responses[index], ensure_ascii=False)[:MAX_RESPONSE_CHARS]
        steps.append(step)
        step_of_label[call.get("label")] = len(steps)
    if not steps:
        return None

    lines = [f"Question: {question}"]
    if policy:
        lines.append(f"Tool usage policy: {policy}")
    lines.append("Plan: " + json.dumps({"steps": steps}, ensure_ascii=False))
    lines.append("Answer: " + json.dumps(answer, ensure_ascii=False)[:MAX_RESPONSE_CHARS])
    return "\n".join(lines), frozenset(step["tool"] for step in steps)


def excluded_uuids(capability_directory: str, split_path: Path = EXCLUDED_SPLIT) -> set:
    if not split_path.exists():
        logger.warning("split manifest %s not found; no train items are excluded", split_path)
        return set()
    manifest = json.loads(split_path.read_text())
    domains = manifest.get("capabilities", {}).get(capability_directory, {})
    return {uuid for uuids in domains.values() for uuid in uuids}


def load_examples(capability_directory: str, train_dir: Path = TRAIN_DIR,
                  split_path: Path = EXCLUDED_SPLIT) -> List[Example]:
    excluded = excluded_uuids(capability_directory, split_path)
    inputs_dir = train_dir / capability_directory / "input"
    policies = {}
    for path in sorted(inputs_dir.glob("*.json")):
        for item in json.loads(path.read_text()):
            policies[item.get("uuid")] = (item.get("additional_instructions") or "").strip()

    examples = []
    for path in sorted((train_dir / capability_directory / "output").glob("*.json")):
        for item in json.loads(path.read_text()):
            uuid = item.get("uuid")
            if uuid in excluded or not item.get("output"):
                continue
            turn = item["output"][-1]
            formatted = format_example(turn.get("query", ""), policies.get(uuid, ""), turn.get("sequence"),
                                       turn.get("answer"))
            if formatted is None:
                continue
            text, tools = formatted
            examples.append(Example(uuid=uuid, question=turn.get("query", ""), policy=policies.get(uuid, ""),
                                    tools=tools, text=text))
    logger.info("loaded %d few-shot examples for %s (%d dev items excluded)",
                len(examples), capability_directory, len(excluded))
    return examples


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


class ExampleStore:
    """Retrieves the train examples most similar to a question; see the module docstring."""

    def __init__(self, examples: List[Example], encoder=None):
        self.examples = examples
        self._encoder = encoder
        self._embeddings = self._encode([e.question for e in examples]) if examples else np.zeros((0, 1))

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        encoder = self._encoder or _encoder()
        vectors = np.asarray(encoder.encode(list(texts), convert_to_numpy=True), dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def select(self, question: str, available_tools: Sequence[str], k: int) -> List[Example]:
        """The k most similar examples whose tools all exist in available_tools."""
        if k <= 0 or not self.examples:
            return []
        available = set(available_tools)
        compatible = [i for i, example in enumerate(self.examples)
                      if example.tools <= available and example.question.strip() != question.strip()]
        if not compatible:
            return []
        similarities = self._embeddings[compatible] @ self._encode([question])[0]
        best = np.argsort(similarities)[::-1][:k]
        return [self.examples[compatible[i]] for i in best]


_STORES: Dict[int, ExampleStore] = {}


def example_store_for(capability_id: int) -> ExampleStore:
    """The example store of a capability, built once per process."""
    if capability_id not in _STORES:
        _STORES[capability_id] = ExampleStore(load_examples(CAPABILITY_DIRECTORIES[capability_id]))
    return _STORES[capability_id]
