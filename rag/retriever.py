"""Step 6 - Retrieval: dense semantic search (Top-k by cosine similarity).

retrieve() vectorises the question, queries the Chroma HNSW index and returns
the Top-k chunks. With expand=True (default) the question is also translated
into English (query_rewriting.to_english) and both result lists are merged,
keeping for each chunk its best similarity.
"""
from dataclasses import dataclass

from . import config
from .embeddings import embed_query
from .vector_store import get_collection


@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    text: str
    metadata: dict
    similarity: float          # 1 - cosine distance
    query: str = ""            # formulation of the question that retrieved it


def search(query: str, top_k: int) -> list[RetrievedChunk]:
    """Single dense search in the vector store."""
    res = get_collection().query(query_embeddings=[embed_query(query)], n_results=top_k,
                                 include=["documents", "metadatas", "distances"])
    return [RetrievedChunk(0, cid, doc, meta, round(1 - dist, 4), query)
            for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                            res["metadatas"][0], res["distances"][0])]


def retrieve(question: str, top_k: int = config.TOP_K,
             expand: bool = config.QUERY_TRANSLATION) -> list[RetrievedChunk]:
    queries = [question]
    if expand:
        from .query_rewriting import to_english
        english = to_english(question)
        if english.strip().lower() != question.strip().lower():
            queries.append(english)
    best: dict[str, RetrievedChunk] = {}
    for q in queries:
        for c in search(q, top_k):
            if c.chunk_id not in best or c.similarity > best[c.chunk_id].similarity:
                best[c.chunk_id] = c
    ranked = sorted(best.values(), key=lambda c: c.similarity, reverse=True)[:top_k]
    for i, c in enumerate(ranked, 1):
        c.rank = i
    return ranked


def filter_relevant(chunks: list[RetrievedChunk],
                    min_similarity: float = config.MIN_SIMILARITY) -> list[RetrievedChunk]:
    """Keep only chunks above the similarity threshold (guard against off-topic questions)."""
    return [c for c in chunks if c.similarity >= min_similarity]
