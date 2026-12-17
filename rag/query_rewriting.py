"""Optional improvement of step 6: cross-lingual query expansion.

The corpus is in English and nomic-embed-text is mostly English, so a French
question gets lower similarities and sometimes the wrong chunks. The LLM
translates the question into English; retrieval is then run with both
formulations and the results are merged (see retriever.retrieve).
"""
import functools
import re

import ollama

from . import config

_client = ollama.Client(host=config.OLLAMA_HOST)

TRANSLATE_PROMPT = ("Translate the following question into English. If it is already in English, "
                    "repeat it unchanged. Output only the question, nothing else.\n\nQuestion: {q}")


EN_HINTS = re.compile(r"\b(what|which|who|how|why|when|where|is|are|does|do|the|of)\b", re.I)
NON_EN_HINTS = re.compile(r"[àâçéèêëîïôûùüÿœ]|\b(quel|quelle|quels|quelles|qui|comment|pourquoi|est|les|des|une?|dans)\b", re.I)


def looks_english(question: str) -> bool:
    return bool(EN_HINTS.search(question)) and not NON_EN_HINTS.search(question)


@functools.lru_cache(maxsize=256)
def to_english(question: str) -> str:
    if looks_english(question):          # no LLM call needed
        return question
    resp = _client.chat(model=config.LLM_MODEL,
                        messages=[{"role": "user", "content": TRANSLATE_PROMPT.format(q=question)}],
                        options={"temperature": 0, "num_predict": 120,
                                 "num_ctx": 8192})  # same num_ctx as generation: no model reload
    text = resp["message"]["content"].strip().strip('"').strip()
    return text.splitlines()[0] if text else question
