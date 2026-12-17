"""Evaluation of the 5 test cases of the answer sheet (T1 -> T5).

Usage:  python -m scripts.run_tests
Writes results/test_results.md and results/test_results.json
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from rag import config
from rag.chunking import location
from rag.pipeline import answer_question

TESTS = [
    {"id": "T1", "type": "explicite",
     "question": "What is the non-parametric memory used in the RAG models of Lewis et al.?",
     "expected": "A dense vector index of Wikipedia, accessed with a pre-trained neural retriever "
                 "(DPR). (lewis2020 p.1-2)",
     "expected_sources": ["lewis2020_rag_knowledge_intensive_nlp.pdf"]},
    {"id": "T2", "type": "explicite",
     "question": "Qui a créé word2vec et en quelle année ?",
     "expected": "Une équipe de Google dirigée par Tomas Mikolov, en 2013. "
                 "(wikipedia_word_embedding, section Development and history)",
     "expected_sources": ["wikipedia_word_embedding.md"]},
    {"id": "T3", "type": "multi-passages",
     "question": "What are the main challenges and limitations of retrieval-augmented generation?",
     "expected": "RAG does not remove the need for retraining entirely; LLMs may not recognise when "
                 "they lack information; conflicting or outdated sources can be merged into misleading "
                 "answers; the model may misinterpret retrieved data; risk of RAG poisoning. "
                 "(wikipedia_retrieval_augmented_generation, sections Challenges + RAG poisoning)",
     "expected_sources": ["wikipedia_retrieval_augmented_generation.md"]},
    {"id": "T4", "type": "reformulation (de T1)",
     "question": "Dans l'article de Lewis et al., où le modèle va-t-il chercher les connaissances "
                 "externes qu'il utilise pour générer ses réponses ?",
     "expected": "Dans un index vectoriel dense de Wikipédia, interrogé par un retriever neuronal "
                 "pré-entraîné (DPR). (lewis2020 p.1-3)",
     "expected_sources": ["lewis2020_rag_knowledge_intensive_nlp.pdf"]},
    {"id": "T5", "type": "absente",
     "question": "Combien de paramètres possède GPT-4 ?",
     "expected": "Refus attendu (GPT-4 n'apparaît dans aucun document du corpus).",
     "expected_sources": []},
]


def main():
    out_dir = Path(config.ROOT_DIR / "results")
    out_dir.mkdir(exist_ok=True)
    rows = []
    for t in TESTS:
        r = answer_question(t["question"])
        retrieved = [{"rank": c.rank, "chunk_id": c.chunk_id, "location": location(c.metadata),
                      "similarity": c.similarity} for c in r.retrieved]
        cited = sorted({c.metadata["source"] for c in r.sources})
        rows.append({**t, "answer": r.answer, "insufficient": r.insufficient,
                     "retrieved": retrieved, "cited_sources": cited,
                     "cited_locations": [f'{c.metadata["source"]} {location(c.metadata)}' for c in r.sources],
                     "seconds": round(r.seconds, 1)})
        print(f"\n=== {t['id']} ({t['type']}) — {r.seconds:.1f}s")
        print(f"Q : {t['question']}")
        for c in retrieved:
            print(f"   [{c['rank']}] {c['similarity']:.3f}  {c['chunk_id']}  {c['location']}")
        print(f"R : {r.answer}")
        print(f"Sources citées : {rows[-1]['cited_locations'] or 'aucune'}")

    (out_dir / "test_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    md = ["# Résultats des tests T1-T5\n",
          f"LLM `{config.LLM_MODEL}` · embeddings `{config.EMBED_MODEL}` · Top-k {config.TOP_K} · "
          f"seuil {config.MIN_SIMILARITY}\n"]
    for r in rows:
        md += [f"## {r['id']} — {r['type']}", f"**Question :** {r['question']}  ",
               f"**Réponse attendue :** {r['expected']}  ", f"**Réponse générée :** {r['answer']}  ",
               f"**Sources citées :** {', '.join(r['cited_locations']) or 'aucune'}  ",
               "**Top-k récupérés :**", *[f"- [{c['rank']}] {c['similarity']:.3f} — "
                                         f"{c['chunk_id']} ({c['location']})" for c in r["retrieved"]], ""]
    (out_dir / "test_results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nRésultats écrits dans {out_dir}")


if __name__ == "__main__":
    main()
