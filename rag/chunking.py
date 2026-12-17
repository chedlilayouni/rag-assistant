"""Step 3 - Chunking & metadata.

RecursiveCharacterTextSplitter (LangChain Text Splitters) cuts on paragraph,
then line, then sentence, then word boundaries, so chunks stay readable.
Each PDF page / Markdown section is split separately: a chunk never mixes two
pages, which keeps the page number exact for citations.
"""
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .loader import RawUnit


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_documents(units: list[RawUnit], chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,                      # unit = characters
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks: list[Chunk] = []
    per_doc_counter: dict[str, int] = {}
    for unit in units:
        for piece in splitter.split_text(unit.text):
            src = unit.metadata["source"]
            idx = per_doc_counter.get(src, 0)
            per_doc_counter[src] = idx + 1
            meta = dict(unit.metadata)
            meta.update({"chunk_index": idx, "n_chars": len(piece)})
            chunks.append(Chunk(chunk_id=f"{src}::{idx:04d}", text=piece, metadata=meta))
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text actually embedded: a short contextual header (document title + section or
    page) followed by the chunk. A chunk that starts mid-section ("While it improves
    accuracy...") becomes findable by its topic. The stored/displayed text is unchanged."""
    m = chunk.metadata
    where = f"Section: {m['section']}" if m.get("section") else f"Page {m.get('page')}"
    return f"Document: {m['title']} | {where}\n{chunk.text}"


def location(meta: dict) -> str:
    """Human readable location of a chunk: page for PDFs, section for Markdown."""
    if meta.get("page"):
        return f"p. {meta['page']}"
    return f"section « {meta.get('section', '')} »"
