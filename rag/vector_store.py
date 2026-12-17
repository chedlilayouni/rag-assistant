"""Step 5 - Indexing & storage in a persistent ChromaDB collection.

Index type: HNSW (Chroma's default ANN index) with cosine distance.
The collection is stored on disk in data/chroma/ and rebuilt by scripts/ingest.py.
"""
import chromadb

from . import config
from .chunking import Chunk, embedding_text
from .embeddings import embed_documents


def get_client() -> chromadb.ClientAPI:
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection():
    return get_client().get_collection(config.COLLECTION_NAME)


def build_index(chunks: list[Chunk], batch_size: int = 64) -> dict:
    """(Re)create the collection, embed all chunks and store them with their metadata."""
    client = get_client()
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)
    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL},
    )
    dim = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vectors = embed_documents([embedding_text(c) for c in batch])
        dim = len(vectors[0])
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=vectors,
            metadatas=[c.metadata for c in batch],
        )
    return {"collection": config.COLLECTION_NAME, "count": collection.count(),
            "dimension": dim, "index": "HNSW", "distance": "cosine",
            "path": str(config.CHROMA_DIR)}


def index_stats() -> dict:
    col = get_collection()
    sample = col.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
    return {"collection": col.name, "count": col.count(), "dimension": dim,
            "index": "HNSW", "distance": col.metadata.get("hnsw:space", "l2"),
            "embed_model": col.metadata.get("embed_model", "")}
