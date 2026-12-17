"""Retrieve tools with BM25 and embeddings, then rerank with Tool-Rank."""

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_core.tools import StructuredTool
from sentence_transformers import SentenceTransformer

from agents.components.tool_shortlister import ToolSelection

CANDIDATE_LIMIT = 60
RERANKER = "Lux1997/Tool-Rank-4B"
RERANKER_REVISION = "6035dc96901842c1b1b9a46060073b4c1356bfb7"
RERANKER_DIRECTORY = Path(__file__).resolve().parents[2] / "data/models/Tool-Rank-4B"


def terms(text: str) -> list[str]:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return re.findall(r"[^\W_]+", text.lower())


def tool_document(tool: StructuredTool) -> str:
    properties = tool.args
    arguments = [
        f"{name} ({spec.get('type', 'value')}): {spec.get('description', '')}"
        for name, spec in properties.items()
    ]
    return "\n".join([tool.name, tool.description, *arguments])


class BM25Index:
    def __init__(self, documents: list[str]):
        self.frequencies = [Counter(terms(document)) for document in documents]
        document_frequency = Counter(term for counts in self.frequencies for term in counts)
        lengths = [sum(counts.values()) for counts in self.frequencies]
        average_length = (sum(lengths) / len(lengths) if lengths else 0) or 1
        self.normalizers = [1.2 * (0.25 + 0.75 * length / average_length) for length in lengths]
        self.idf = {
            term: math.log1p((len(documents) - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def rank(self, query: str) -> list[int]:
        query_terms = sorted(set(terms(query)) & self.idf.keys())
        scores = [
            sum(
                self.idf[term] * 2.2 * counts[term] / (counts[term] + normalizer)
                for term in query_terms if term in counts
            )
            for counts, normalizer in zip(self.frequencies, self.normalizers)
        ]
        return sorted((idx for idx, score in enumerate(scores) if score > 0),
                      key=scores.__getitem__, reverse=True)


@lru_cache(maxsize=1)
def embedding_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


@lru_cache(maxsize=1)
def load_reranker():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = RERANKER_DIRECTORY if RERANKER_DIRECTORY.is_dir() else RERANKER
    options = dict(revision=RERANKER_REVISION, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left", **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, **options).eval()
    return tokenizer, model


def tool_rank_scores(query: str, documents: list[str]) -> list[float]:
    import torch

    tokenizer, model = load_reranker()
    # Tool-REX's pointwise relevance prompt and true/false next-token scoring.
    prefix = tokenizer.encode(
        '<|im_start|>system\nJudge whether the Tool Document meets the requirements based on the Query '
        'and the Instruct provided. Note that the answer can only be "true" or "false".'
        '<|im_end|>\n<|im_start|>user\n',
        add_special_tokens=False,
    )
    suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                              add_special_tokens=False)
    true_id, = tokenizer.encode("true", add_special_tokens=False)
    false_id, = tokenizer.encode("false", add_special_tokens=False)
    query_ids = tokenizer.encode(f"Query: {query}\nPassage: ", add_special_tokens=False)
    passages = tokenizer(
        documents, max_length=512, truncation=True, add_special_tokens=False
    ).input_ids
    ordered_indices = sorted(range(len(passages)), key=lambda index: len(passages[index]))
    scores = [0.0] * len(passages)
    with torch.inference_mode():
        for start in range(0, len(ordered_indices), 8):
            batch_indices = ordered_indices[start:start + 8]
            batch = [prefix + query_ids + passages[index] + suffix for index in batch_indices]
            inputs = tokenizer.pad({"input_ids": batch}, padding=True, return_tensors="pt")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
            batch_scores = (logits[:, true_id].float() - logits[:, false_id].float()).tolist()
            for index, score in zip(batch_indices, batch_scores, strict=True):
                scores[index] = score
    return scores


class HybridToolShortlister:
    max_top_k = CANDIDATE_LIMIT

    def __init__(self, top_k: int):
        if not 0 < top_k <= CANDIDATE_LIMIT:
            raise ValueError(f"the hybrid shortlister requires --top-k-tools between 1 and {CANDIDATE_LIMIT}")
        self.top_k = top_k

    def encode_tools(self, tools: list[StructuredTool]) -> None:
        self.pinned = [tool for tool in tools if tool.name.startswith("query_")]
        self.tools = [tool for tool in tools if not tool.name.startswith("query_")]
        self.documents = [tool_document(tool) for tool in self.tools]
        # Built even when the pinned tools fill top_k: a module may remove them for an item.
        if self.tools:
            self.index = BM25Index(self.documents)
            self.embeddings = embedding_model().encode(self.documents, normalize_embeddings=True)

    def select(self, query: str, tools: list[StructuredTool]) -> ToolSelection:
        """Pick from tools, a subset of the catalog given to encode_tools (e.g. after a module removed some)."""
        allowed_names = {tool.name for tool in tools}
        pinned = [tool for tool in self.pinned if tool.name in allowed_names]
        allowed_indices = {index for index, tool in enumerate(self.tools) if tool.name in allowed_names}
        slots = self.top_k - len(pinned)
        if slots <= 0 or not allowed_indices:
            return ToolSelection(pinned, pinned)

        embedding = embedding_model().encode(query, normalize_embeddings=True)
        dense_order = np.argsort(-(self.embeddings @ embedding), kind="stable")
        fused = Counter()
        for ranks in (dense_order, self.index.rank(query)):
            allowed_ranks = [index for index in ranks if index in allowed_indices]
            for rank, index in enumerate(allowed_ranks, start=1):
                fused[index] += 1 / (60 + rank)
        candidate_indices = [index for index, _ in fused.most_common(CANDIDATE_LIMIT - len(pinned))]
        candidates = [self.tools[index] for index in candidate_indices]
        scores = tool_rank_scores(query, [self.documents[index] for index in candidate_indices])
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True)
        return ToolSelection(
            pinned + [tool for _, tool in ranked[:slots]],
            pinned + candidates,
            ranked=True,
        )
