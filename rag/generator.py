"""Step 8 - Answer generation with a local LLM (Ollama) and source attribution."""
import re

import ollama

from . import config
from .retriever import RetrievedChunk

_client = ollama.Client(host=config.OLLAMA_HOST)


def generate(messages: list[dict]) -> str:
    resp = _client.chat(model=config.LLM_MODEL, messages=messages,
                        options={"temperature": config.LLM_TEMPERATURE, "num_ctx": 8192})
    return resp["message"]["content"].strip()


def is_refusal(answer: str) -> bool:
    return config.NO_ANSWER_FR.lower().rstrip(".") in answer.lower()


def cited_sources(answer: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Chunks actually cited in the answer ([n] markers). Unknown numbers are ignored,
    so a source can never be invented by the model."""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [c for c in chunks if c.rank in numbers]
