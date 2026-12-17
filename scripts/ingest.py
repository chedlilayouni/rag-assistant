"""Offline pipeline, steps 1 -> 5: load, clean, chunk, embed and index the corpus.

Usage:  python -m scripts.ingest            (from the project root)
        python -m scripts.ingest --show 2   (also print 2 example chunks)
"""
import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

from rag import config
from rag.chunking import chunk_documents, location
from rag.loader import describe_corpus, load_documents
from rag.preprocessing import preprocess
from rag.vector_store import build_index


def line(title=""):
    print(f"\n{'=' * 20} {title} {'=' * (58 - len(title))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", type=int, default=2, help="number of example chunks to print")
    args = parser.parse_args()
    t0 = time.perf_counter()

    line("1. LOADING")
    for row in describe_corpus():
        print(f"- {row['document']:<45} {row['format']:<4} {row['taille']:<22} {row['url']}")
    units = load_documents()
    print(f"-> {len(units)} unités brutes chargées (pages PDF + sections Markdown)")

    line("2. PARSING & PREPROCESSING")
    units, report = preprocess(units)
    print(f"caractères avant nettoyage : {report['chars_before']:,}")
    print(f"caractères après nettoyage : {report['chars_after']:,}")
    print(f"pages de bibliographie retirées : {', '.join(report['dropped_bibliography']) or 'aucune'}")
    print(f"unités vides retirées : {report['dropped_empty']}  ->  {report['output_units']} unités propres")

    line("3. CHUNKING & METADATA")
    chunks = chunk_documents(units)
    print(f"RecursiveCharacterTextSplitter  chunk_size={config.CHUNK_SIZE}  "
          f"chunk_overlap={config.CHUNK_OVERLAP}  (caractères)")
    per_doc = {}
    for c in chunks:
        per_doc[c.metadata["source"]] = per_doc.get(c.metadata["source"], 0) + 1
    for src, n in per_doc.items():
        print(f"- {src:<45} {n:>4} chunks")
    print(f"-> TOTAL : {len(chunks)} chunks  (taille moyenne "
          f"{sum(len(c.text) for c in chunks) // len(chunks)} caractères)")
    for c in chunks[:: max(1, len(chunks) // max(args.show, 1))][:args.show]:
        print(f"\n--- chunk_id={c.chunk_id}  ({location(c.metadata)})")
        print(f"metadata = {c.metadata}")
        print(f"text = {c.text[:400]}{'...' if len(c.text) > 400 else ''}")

    line("4-5. EMBEDDINGS & INDEXING")
    print(f"modèle d'embedding : {config.EMBED_MODEL} (Ollama)  ->  vector store : ChromaDB")
    stats = build_index(chunks)
    print(f"collection   : {stats['collection']}  ({stats['path']})")
    print(f"vecteurs     : {stats['count']}")
    print(f"dimension    : {stats['dimension']}")
    print(f"index        : {stats['index']}  distance={stats['distance']}")
    print(f"\nIngestion terminée en {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
