"""Show the effect of parsing/preprocessing on one page (raw vs cleaned text).

Usage:  python -m scripts.inspect_pipeline [--page 1] [--chars 900]
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from rag.loader import load_documents
from rag.preprocessing import clean_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="lewis2020_rag_knowledge_intensive_nlp.pdf")
    p.add_argument("--page", type=int, default=1)
    p.add_argument("--chars", type=int, default=900)
    args = p.parse_args()

    unit = next(u for u in load_documents()
                if u.metadata["source"] == args.source and u.metadata["page"] == args.page)
    raw = unit.text
    print(f"===== TEXTE BRUT ({args.source}, p.{args.page}) =====")
    print(raw[:args.chars])
    print(f"\n[ligatures: {sum(raw.count(x) for x in 'ﬁﬂﬀﬃ')}  |  césures en fin de ligne: "
          f"{raw.count('-' + chr(10))}  |  retours à la ligne: {raw.count(chr(10))}]")
    cleaned = clean_text(raw)
    print(f"\n===== TEXTE APRÈS PRÉTRAITEMENT =====")
    print(cleaned[:args.chars])
    print(f"\n[ligatures: {sum(cleaned.count(x) for x in 'ﬁﬂﬀﬃ')}  |  césures en fin de ligne: "
          f"{cleaned.count('-' + chr(10))}  |  retours à la ligne: {cleaned.count(chr(10))}]")


if __name__ == "__main__":
    main()
