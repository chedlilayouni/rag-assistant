"""Step 4 - Embeddings with nomic-embed-text served by Ollama.

nomic-embed-text is trained with task prefixes: documents must be embedded
with "search_document: " and questions with "search_query: ".
Output dimension: 768.
"""
import ollama

from . import config

_client = ollama.Client(host=config.OLLAMA_HOST)


def _embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), batch_size):
        resp = _client.embed(model=config.EMBED_MODEL, input=texts[i:i + batch_size])
        vectors.extend(resp["embeddings"])
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed([f"search_document: {t}" for t in texts])


def embed_query(question: str) -> list[float]:
    return _embed([f"search_query: {question}"])[0]
