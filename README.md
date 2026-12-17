# Assistant documentaire RAG — LLM, prompt engineering et RAG

Mini-projet *Prompt Engineering & Agentic IA* (5ᵉ année Génie Informatique DS, AU 2026/2027).

Application Python de question-réponse fondée sur le **Retrieval-Augmented Generation** : elle répond
uniquement à partir d'un corpus de 4 documents sur les grands modèles de langage, le prompt
engineering, les embeddings et le RAG, et cite ses sources (document + page ou section).
Tout tourne **en local** avec Ollama : aucune clé API n'est nécessaire.

## Corpus (`data/corpus/`)

| Document | Format | Taille | Source |
|---|---|---|---|
| Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020) | PDF | 19 pages | https://arxiv.org/pdf/2005.11401v4 |
| Wikipedia — *Retrieval-augmented generation* | Markdown | ~1 800 mots (~4 p.) | https://en.wikipedia.org/w/index.php?title=Retrieval-augmented_generation&oldid=1391273987 |
| Wikipedia — *Prompt engineering* | Markdown | ~2 850 mots (~6 p.) | https://en.wikipedia.org/w/index.php?title=Prompt_engineering&oldid=1392016786 |
| Wikipedia — *Word embedding* | Markdown | ~1 500 mots (~3 p.) | https://en.wikipedia.org/w/index.php?title=Word_embedding&oldid=1391467987 |

≈ 32 pages au total, en anglais. Les articles Wikipédia (licence CC BY-SA 4.0) ont été extraits
en texte brut via l'API MediaWiki à une révision figée (`oldid`), sections « References / See also »
retirées. Les URL sont aussi dans `data/corpus/sources.csv`.

## Pipeline et traçabilité

| Étape | Fichier | Fonction(s) |
|---|---|---|
| 1. Loading | `rag/loader.py` | `load_documents`, `load_pdf`, `load_markdown`, `describe_corpus` |
| 2. Parsing & preprocessing | `rag/preprocessing.py` | `preprocess`, `clean_text`, `remove_bibliography` |
| 3. Chunking & metadata | `rag/chunking.py` | `chunk_documents`, `embedding_text` |
| 4. Embeddings | `rag/embeddings.py` | `embed_documents`, `embed_query` |
| 5. Indexing & storage | `rag/vector_store.py` | `build_index`, `index_stats` |
| 6. Retrieval | `rag/retriever.py` (+ `rag/query_rewriting.py`) | `retrieve`, `search`, `filter_relevant` (+ `to_english`) |
| 7. Context augmentation | `rag/prompting.py` | `build_messages`, `format_context`, `SYSTEM_PROMPT` |
| 8. Answer generation | `rag/generator.py`, `rag/pipeline.py` | `generate`, `cited_sources`, `is_refusal`, `answer_question` |
| Interface | `app.py` | Streamlit (chat, sources, mode diagnostic, historique) |

### Choix techniques

| Composant | Choix | Justification |
|---|---|---|
| Parsing PDF | PyMuPDF | rapide, extraction page par page (numéro de page conservé pour les citations) |
| Chunking | `RecursiveCharacterTextSplitter` (LangChain), 1000 caractères, recouvrement 150 | coupe sur paragraphes puis phrases ; découpage par page/section pour des citations exactes |
| Embeddings | `nomic-embed-text` via Ollama (768 dimensions) | local, gratuit, contexte 8192 tokens, préfixes `search_document:` / `search_query:` |
| Vector store | ChromaDB persistant, index HNSW, distance cosinus | stockage des métadonnées avec les vecteurs, persistance disque, aucune infrastructure |
| LLM | `llama3.1:8b` via Ollama, température 0.1 | local (pas de clé API), bon suivi d'instructions, répond en français et en anglais |
| Interface | Streamlit | chat, historique de session et composants de diagnostic en quelques lignes |

### Gestion des questions hors corpus (double garde-fou)
1. **Seuil de similarité** (`MIN_SIMILARITY = 0.55`) : si aucun chunk n'atteint le seuil, le LLM n'est
   pas appelé et l'application répond « Je ne trouve pas cette information dans les documents du corpus. »
2. **Consigne du prompt** : le LLM doit répondre exactement cette phrase si les extraits ne contiennent
   pas la réponse ; dans ce cas aucune source n'est affichée. Les citations `[n]` sont vérifiées :
   un numéro qui ne correspond à aucun extrait est ignoré, donc aucune source ne peut être inventée.

### Améliorations (facultatives)
- **Traduction de la requête** : le corpus et le modèle d'embedding sont anglophones ; une question en
  français est traduite en anglais par le LLM, la recherche est lancée avec les deux formulations et les
  résultats sont fusionnés (meilleure similarité par chunk). Désactivable : `RAG_QUERY_TRANSLATION=0`.
- **En-tête contextuel des chunks** : le texte embarqué est préfixé par « Document : titre | Section/Page »
  pour qu'un chunk commençant en milieu de section reste trouvable par son thème.
- **Suppression de la bibliographie** du PDF (pages 10 à 17), qui polluait la recherche.

## Installation

Prérequis : Python 3.11+, [Ollama](https://ollama.com/download) installé et lancé.

```bash
git clone <url-du-depot>
cd rag-assistant
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

## Lancement

```bash
# 1. Construire l'index (étapes 1 à 5) : affiche documents, nettoyage, chunks, nombre de vecteurs
python -m scripts.ingest

# 2. Lancer l'interface
streamlit run app.py
```

Scripts de vérification :

```bash
python -m scripts.inspect_pipeline --page 1          # texte brut vs texte nettoyé
python -m scripts.query "What is RAG-Token?"         # Top-k chunks + réponse + sources
python -m scripts.query "What is RAG?" --no-llm      # retrieval seul
python -m scripts.run_tests                          # tests T1-T5 -> results/test_results.md
```

## Configuration

Toutes les valeurs de `rag/config.py` se surchargent par variable d'environnement :
`OLLAMA_HOST`, `RAG_LLM_MODEL`, `RAG_EMBED_MODEL`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`,
`RAG_MIN_SIMILARITY`, `RAG_QUERY_TRANSLATION`. Aucun secret n'est stocké dans le dépôt.

## Structure

```
rag-assistant/
├── app.py                  interface Streamlit
├── rag/                    pipeline (un module par étape)
├── scripts/                ingest, query, inspect_pipeline, run_tests
├── data/corpus/            4 documents + sources.csv
├── results/                résultats des tests T1-T5
├── requirements.txt
└── README.md
```
