import numpy as np
from langchain_core.tools import StructuredTool

from agents.components import hybrid_shortlister


def test_bm25_matches_words_inside_tool_names():
    index = hybrid_shortlister.BM25Index([
        "get_student_id",
        "get_students payment_due",
        "get_students payment_received",
    ])

    ranking = index.rank("Which students have payment due?")

    assert ranking[0] == 1
    assert 0 not in ranking


class EmbeddingStub:
    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return np.array([1.0, 0.0])
        return np.array([[1.0, 0.0]] * len(texts))


def stub_models(monkeypatch):
    monkeypatch.setattr(hybrid_shortlister, "embedding_model", EmbeddingStub)
    monkeypatch.setattr(
        hybrid_shortlister, "tool_rank_scores",
        lambda query, docs: [float(document.startswith("get_payment_due")) for document in docs],
    )


def fixture_tools():
    return [
        StructuredTool.from_function(lambda: "", name=name, description="Fixture tool")
        for name in ["query_students", "get_payment_received", "get_payment_due", "get_balance"]
    ]


def test_hybrid_reranks_candidates_and_preserves_query_tools(monkeypatch):
    stub_models(monkeypatch)
    tools = fixture_tools()
    shortlister = hybrid_shortlister.HybridToolShortlister(top_k=2)
    shortlister.encode_tools(tools)

    selection = shortlister.select("Which students have payment due?", tools)

    assert [tool.name for tool in selection.tools] == ["query_students", "get_payment_due"]
    assert {tool.name for tool in selection.candidates} == {tool.name for tool in tools}


def test_hybrid_picks_only_from_the_tools_it_is_given(monkeypatch):
    stub_models(monkeypatch)
    tools = fixture_tools()
    shortlister = hybrid_shortlister.HybridToolShortlister(top_k=1)
    shortlister.encode_tools(tools)
    # A module removed the retriever and the best match; the pinned retriever filled top_k before.
    allowed = [tool for tool in tools if tool.name not in {"query_students", "get_payment_due"}]

    selection = shortlister.select("Which students have payment due?", allowed)

    assert len(selection.tools) == 1
    assert selection.tools[0].name in {"get_payment_received", "get_balance"}
    assert {tool.name for tool in selection.candidates} == {"get_payment_received", "get_balance"}
