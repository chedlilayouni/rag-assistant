# Résultats des tests T1-T5

LLM `llama3.1:8b` · embeddings `nomic-embed-text` · Top-k 4 · seuil 0.55

## T1 — explicite
**Question :** What is the non-parametric memory used in the RAG models of Lewis et al.?  
**Réponse attendue :** A dense vector index of Wikipedia, accessed with a pre-trained neural retriever (DPR). (lewis2020 p.1-2)  
**Réponse générée :** The non-parametric memory used in the RAG models of Lewis et al. is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever. [1][3]  
**Sources citées :** lewis2020_rag_knowledge_intensive_nlp.pdf p. 7, lewis2020_rag_knowledge_intensive_nlp.pdf p. 1  
**Top-k récupérés :**
- [1] 0.797 — lewis2020_rag_knowledge_intensive_nlp.pdf::0035 (p. 7)
- [2] 0.773 — lewis2020_rag_knowledge_intensive_nlp.pdf::0044 (p. 9)
- [3] 0.756 — lewis2020_rag_knowledge_intensive_nlp.pdf::0001 (p. 1)
- [4] 0.737 — wikipedia_retrieval_augmented_generation.md::0018 (section « Challenges »)

## T2 — explicite
**Question :** Qui a créé word2vec et en quelle année ?  
**Réponse attendue :** Une équipe de Google dirigée par Tomas Mikolov, en 2013. (wikipedia_word_embedding, section Development and history)  
**Réponse générée :** Tomas Mikolov a créé word2vec en 2013. [1]  
**Sources citées :** wikipedia_word_embedding.md section « Development and history of the approach »  
**Top-k récupérés :**
- [1] 0.771 — wikipedia_word_embedding.md::0004 (section « Development and history of the approach »)
- [2] 0.639 — wikipedia_word_embedding.md::0011 (section « Software »)
- [3] 0.606 — wikipedia_word_embedding.md::0008 (section « For biological sequences: BioVectors »)
- [4] 0.604 — wikipedia_word_embedding.md::0013 (section « Ethical implications »)

## T3 — multi-passages
**Question :** What are the main challenges and limitations of retrieval-augmented generation?  
**Réponse attendue :** RAG does not remove the need for retraining entirely; LLMs may not recognise when they lack information; conflicting or outdated sources can be merged into misleading answers; the model may misinterpret retrieved data; risk of RAG poisoning. (wikipedia_retrieval_augmented_generation, sections Challenges + RAG poisoning)  
**Réponse générée :** According to the excerpts, the main challenges and limitations of retrieval-augmented generation are:

* Continuing challenges around evaluation [1]
* Challenges around ethics [1]
* Challenges around clinical reliability [1]
* The need for frequent retraining is reduced, but not eliminated, as new information may require retraining the model [4]

Note that the excerpts do not provide a comprehensive list of challenges and limitations, but rather mention a few specific ones.  
**Sources citées :** wikipedia_retrieval_augmented_generation.md section « Applications », wikipedia_retrieval_augmented_generation.md section « Process »  
**Top-k récupérés :**
- [1] 0.812 — wikipedia_retrieval_augmented_generation.md::0008 (section « Applications »)
- [2] 0.810 — wikipedia_prompt_engineering.md::0023 (section « Retrieval-augmented generation (RAG) »)
- [3] 0.800 — wikipedia_retrieval_augmented_generation.md::0000 (section « Introduction »)
- [4] 0.789 — wikipedia_retrieval_augmented_generation.md::0005 (section « Process »)

## T4 — reformulation (de T1)
**Question :** Dans l'article de Lewis et al., où le modèle va-t-il chercher les connaissances externes qu'il utilise pour générer ses réponses ?  
**Réponse attendue :** Dans un index vectoriel dense de Wikipédia, interrogé par un retriever neuronal pré-entraîné (DPR). (lewis2020 p.1-3)  
**Réponse générée :** Le modèle RAG (Retrieval-Augmented Generation) va chercher les connaissances externes dans un mémoire non-paramétrique (retrieval-based) qui est différent de son mémoire paramétrique. Ce mémoire non-paramétrique permet au modèle de récupérer et d'utiliser des données supplémentaires au-delà de son ensemble d'entraînement original. [3]

Il est également mentionné que le modèle RAG ne nécessite pas de reformation de l'ensemble d'entraînement pour ajouter de nouvelles connaissances, mais plutôt une simple mise à jour du mémoire externe. [3]

Enfin, l'article de Lewis et al. mentionne que le modèle RAG combine un mémoire paramétrique avec un mémoire non-paramétrique, ce qui permet d'ajouter et de réviser facilement les connaissances. [2]  
**Sources citées :** lewis2020_rag_knowledge_intensive_nlp.pdf p. 1, wikipedia_retrieval_augmented_generation.md section « Process »  
**Top-k récupérés :**
- [1] 0.672 — lewis2020_rag_knowledge_intensive_nlp.pdf::0029 (p. 6)
- [2] 0.669 — lewis2020_rag_knowledge_intensive_nlp.pdf::0002 (p. 1)
- [3] 0.668 — wikipedia_retrieval_augmented_generation.md::0005 (section « Process »)
- [4] 0.667 — wikipedia_prompt_engineering.md::0026 (section « Using language models to generate prompts »)

## T5 — absente
**Question :** Combien de paramètres possède GPT-4 ?  
**Réponse attendue :** Refus attendu (GPT-4 n'apparaît dans aucun document du corpus).  
**Réponse générée :** Je ne trouve pas cette information dans les documents du corpus.  
**Sources citées :** aucune  
**Top-k récupérés :**
- [1] 0.666 — lewis2020_rag_knowledge_intensive_nlp.pdf::0056 (p. 19)
- [2] 0.609 — lewis2020_rag_knowledge_intensive_nlp.pdf::0054 (p. 18)
- [3] 0.596 — lewis2020_rag_knowledge_intensive_nlp.pdf::0055 (p. 19)
- [4] 0.592 — wikipedia_prompt_engineering.md::0033 (section « History »)
