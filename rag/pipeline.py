"""Orchestration of the query-time steps 6 -> 8 (retrieve, augment, generate)."""
from dataclasses import dataclass, field
import time

from . import config
from .generator import cited_sources, generate, is_refusal
from .prompting import build_messages
from .retriever import RetrievedChunk, filter_relevant, retrieve


@dataclass
class RAGAnswer:
    question: str
    answer: str
    retrieved: list[RetrievedChunk]                 # raw Top-k (diagnostic mode)
    used_context: list[RetrievedChunk]              # chunks above the threshold, sent to the LLM
    sources: list[RetrievedChunk] = field(default_factory=list)  # chunks cited in the answer
    insufficient: bool = False
    messages: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def answer_question(question: str, history: list[dict] | None = None,
                    top_k: int = config.TOP_K,
                    min_similarity: float = config.MIN_SIMILARITY,
                    expand: bool = config.QUERY_TRANSLATION) -> RAGAnswer:
    start = time.perf_counter()
    retrieved = retrieve(question, top_k=top_k, expand=expand)
    relevant = filter_relevant(retrieved, min_similarity)

    # Guard 1: nothing in the corpus is close enough -> no LLM call, explicit refusal.
    if not relevant:
        return RAGAnswer(question, config.NO_ANSWER_FR, retrieved, [], [], True,
                         seconds=time.perf_counter() - start)

    messages = build_messages(question, relevant, history)
    answer = generate(messages)

    # Guard 2: the LLM itself states that the context does not answer.
    insufficient = is_refusal(answer)
    sources = [] if insufficient else cited_sources(answer, relevant)
    if not insufficient and not sources:      # model forgot to cite -> show the context used
        sources = relevant
    return RAGAnswer(question, answer, retrieved, relevant, sources, insufficient,
                     messages, time.perf_counter() - start)
