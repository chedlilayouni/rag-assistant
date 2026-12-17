"""Ask one question from the command line and print the Top-k chunks + the answer.

Usage:  python -m scripts.query "What is RAG?"  [--k 4]  [--no-llm]
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from rag import config
from rag.chunking import location
from rag.pipeline import answer_question
from rag.retriever import retrieve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--no-llm", action="store_true", help="retrieval only")
    args = p.parse_args()

    print(f"QUESTION : {args.question}\n")
    if args.no_llm:
        chunks = retrieve(args.question, args.k)
    else:
        result = answer_question(args.question, top_k=args.k)
        chunks = result.retrieved
    print(f"--- Top-{args.k} chunks (similarité cosinus, seuil {config.MIN_SIMILARITY})")
    for c in chunks:
        print(f"\n[{c.rank}] sim={c.similarity:.3f}  {c.metadata['source']}  {location(c.metadata)}"
              f"  ({c.chunk_id})")
        print("    " + c.text[:300].replace("\n", " ") + ("..." if len(c.text) > 300 else ""))
    if not args.no_llm:
        print(f"\n--- RÉPONSE ({config.LLM_MODEL}, {result.seconds:.1f} s)\n{result.answer}")
        print("\n--- SOURCES")
        for c in result.sources:
            print(f"[{c.rank}] {c.metadata['title']} — {location(c.metadata)} — {c.metadata['url']}")
        if not result.sources:
            print("aucune (information absente du corpus)")


if __name__ == "__main__":
    main()
