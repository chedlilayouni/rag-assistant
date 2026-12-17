"""Central configuration of the RAG pipeline.

Every value can be overridden with an environment variable, so nothing
secret or machine-specific is hard-coded in the repository.
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = Path(os.getenv("RAG_CORPUS_DIR", ROOT_DIR / "data" / "corpus"))
CHROMA_DIR = Path(os.getenv("RAG_CHROMA_DIR", ROOT_DIR / "data" / "chroma"))
COLLECTION_NAME = os.getenv("RAG_COLLECTION", "rag_corpus")

# Ollama (local inference server, no API key needed)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3.1:8b")
LLM_TEMPERATURE = float(os.getenv("RAG_LLM_TEMPERATURE", "0.1"))

# Chunking (unit: characters)
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

# Retrieval
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
# Cosine similarity under which a chunk is considered irrelevant.
# If no retrieved chunk reaches it, the assistant declares the information missing.
MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.55"))
# Translate non-English questions into English before retrieval (corpus is in English)
QUERY_TRANSLATION = os.getenv("RAG_QUERY_TRANSLATION", "1") == "1"

# Message returned when the corpus does not contain the answer
NO_ANSWER_FR = "Je ne trouve pas cette information dans les documents du corpus."
