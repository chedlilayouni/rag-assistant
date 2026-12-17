"""Step 7 - Context augmentation: build the prompt from the question and the chunks."""
from . import config
from .chunking import location
from .retriever import RetrievedChunk

SYSTEM_PROMPT = f"""You are a documentary assistant. You answer ONLY from the numbered context excerpts provided.
Rules:
1. Use only facts stated in the excerpts. Never use outside knowledge.
2. After each statement, cite the excerpt(s) used with their number in square brackets, e.g. [1] or [2][3].
3. If the excerpts do not contain the answer, reply exactly: "{config.NO_ANSWER_FR}" and nothing else.
4. Language: if the question is written in English, answer in English; if it is written in French, answer in French.
5. Give a complete but concise answer (2 to 6 sentences, or a short list when several items are asked)."""

CONTEXT_TEMPLATE = "[{n}] (source: {source}, {location})\n{text}"

USER_TEMPLATE = """Context excerpts:
{context}

Question: {question}

Answer (with citations [n]):"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        CONTEXT_TEMPLATE.format(n=c.rank, source=c.metadata["source"],
                                location=location(c.metadata), text=c.text)
        for c in chunks)


def build_messages(question: str, chunks: list[RetrievedChunk],
                   history: list[dict] | None = None) -> list[dict]:
    """Chat messages for the LLM. The last turns of the history are given so that
    follow-up questions can be understood, but facts must come from the context."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(
        context=format_context(chunks), question=question)})
    return messages
