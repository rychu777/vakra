"""Unit tests for agents/components/example_store.py on a small train split written to a temporary directory."""
import json

import numpy as np

from agents.components.example_store import ExampleStore, format_example, load_examples


class WordEncoder:
    """Bag-of-words vectors over a fixed vocabulary, instead of a sentence-transformers model."""
    VOCABULARY = ["flights", "miami", "count", "brand", "rating", "wins"]

    def encode(self, texts, convert_to_numpy=True):
        return np.array([[float(word in text.lower()) for word in self.VOCABULARY] for text in texts])


def test_capability_1_references_become_step_inputs():
    sequence = {"tool_call": [
        {"name": "initialize_active_data", "arguments": {}, "label": "starting_table_var"},
        {"name": "filter_data", "arguments": {"data": "$starting_table_var$", "key_name": "FL_DATE",
                                               "value": "2018/8/1"}, "label": "FILTERED_DF_0"},
        {"name": "aggregate_data", "arguments": {"data": "$FILTERED_DF_0.data_path$", "aggregation_operation": "count"},
         "label": "COUNT"},
    ], "tool_response": [23566]}

    text, tools = format_example("How many flights?", "", sequence, 23566)

    plan = json.loads(text.split("Plan: ")[1].split("\n")[0])
    assert tools == {"filter_data", "aggregate_data"}
    assert plan["steps"][0]["input"] == 0 and plan["steps"][1]["input"] == 1
    assert '"data_label": "<table from step 1>"' in plan["steps"][1]["purpose"]
    assert '"value": "2018/8/1"' in plan["steps"][0]["purpose"]


def test_tool_responses_are_shown_per_step():
    sequence = {"tool_call": [{"name": "get_worst_brand", "arguments": {"star_rating": "1"}},
                              {"name": "get_pct", "arguments": {"brand_name": "River City"}}],
                "tool_response": [[["River City"]], [[28.0]]]}

    text, _ = format_example("Q?", "Only use APIs.", sequence, [[28.0]])

    plan = json.loads(text.split("Plan: ")[1].split("\n")[0])
    assert plan["steps"][0]["purpose"].endswith('returns [["River City"]]')
    assert "Tool usage policy: Only use APIs." in text


def test_load_excludes_dev_items_and_turns_without_tools(tmp_path):
    capability = "capability_3_multihop_reasoning"
    for kind in ("input", "output"):
        (tmp_path / "train" / capability / kind).mkdir(parents=True)
    items = [
        {"uuid": "keep", "output": [{"query": "Q1", "answer": 1, "sequence": {"tool_call": [{"name": "t", "arguments": {}}]}}]},
        {"uuid": "dev", "output": [{"query": "Q2", "answer": 1, "sequence": {"tool_call": [{"name": "t", "arguments": {}}]}}]},
        {"uuid": "no_tools", "output": [{"query": "Q3", "answer": 1, "sequence": {"tool_call": []}}]},
    ]
    (tmp_path / "train" / capability / "output" / "books.json").write_text(json.dumps(items))
    (tmp_path / "train" / capability / "input" / "books.json").write_text(json.dumps([{"uuid": "keep"}]))
    split = tmp_path / "dev.json"
    split.write_text(json.dumps({"capabilities": {capability: {"books": ["dev"]}}}))

    examples = load_examples(capability, train_dir=tmp_path / "train", split_path=split)

    assert [e.uuid for e in examples] == ["keep"]


def test_select_keeps_examples_whose_tools_exist_and_ranks_by_similarity():
    def example(uuid, question, tools):
        sequence = {"tool_call": [{"name": t, "arguments": {}} for t in tools]}
        text, tool_set = format_example(question, "", sequence, None)
        from agents.components.example_store import Example
        return Example(uuid=uuid, question=question, policy="", tools=tool_set, text=text)

    store = ExampleStore([
        example("flights", "How many flights to Miami?", ["filter_data", "aggregate_data"]),
        example("wins", "How many wins?", ["get_wins"]),
        example("other_domain", "Count flights from Miami", ["get_flight_count"]),
    ], encoder=WordEncoder())

    selected = store.select("Count the flights to Miami", ["filter_data", "aggregate_data", "sort_data"], k=2)

    assert [e.uuid for e in selected] == ["flights"]
