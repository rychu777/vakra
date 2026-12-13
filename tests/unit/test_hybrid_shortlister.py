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


def test_hybrid_reranks_candidates_and_preserves_query_tools(monkeypatch):
    class EmbeddingStub:
        def encode(self, texts, **kwargs):
            if isinstance(texts, str):
                return np.array([1.0, 0.0])
            return np.array([[1.0, 0.0]] * len(texts))

    monkeypatch.setattr(hybrid_shortlister, "embedding_model", EmbeddingStub)
    monkeypatch.setattr(
        hybrid_shortlister, "tool_rank_scores",
        lambda query, docs: [float(document.startswith("get_payment_due")) for document in docs],
    )
    tools = [
        StructuredTool.from_function(lambda: "", name=name, description="Fixture tool")
        for name in ["query_students", "get_payment_received", "get_payment_due", "get_balance"]
    ]
    shortlister = hybrid_shortlister.HybridToolShortlister(top_k=2)
    shortlister.encode_tools(tools)

    selection = shortlister.select("Which students have payment due?", tools)

    assert [tool.name for tool in selection.tools] == ["query_students", "get_payment_due"]
    assert {tool.name for tool in selection.candidates} == {tool.name for tool in tools}
