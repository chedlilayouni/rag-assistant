"""Streamlit interface of the RAG documentary assistant.

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from rag import config
from rag.chunking import location
from rag.loader import describe_corpus
from rag.pipeline import RAGAnswer, answer_question
from rag.vector_store import index_stats

st.set_page_config(page_title="Assistant RAG - LLM & RAG", page_icon="📚", layout="wide")


# ---------------------------------------------------------------- sidebar
@st.cache_data(show_spinner=False)
def cached_corpus():
    return describe_corpus()


def load_index_stats():
    try:
        return index_stats()
    except Exception:
        return None


with st.sidebar:
    st.header("📚 Corpus")
    st.caption("Thème : grands modèles de langage, prompt engineering et RAG")
    for row in cached_corpus():
        st.markdown(f"**{row['document']}**  \n{row['format']} · {row['taille']}  \n"
                    f"[source]({row['url']})")

    st.header("🗂️ Index")
    stats = load_index_stats()
    if stats:
        st.markdown(f"ChromaDB · {stats['index']} · {stats['distance']}  \n"
                    f"**{stats['count']}** vecteurs · dimension **{stats['dimension']}**  \n"
                    f"Embeddings : `{stats['embed_model']}`  \nLLM : `{config.LLM_MODEL}`")
    else:
        st.error("Index introuvable. Lancez d'abord : `python -m scripts.ingest`")

    st.header("⚙️ Paramètres")
    top_k = st.slider("Top-k", 1, 10, config.TOP_K)
    min_sim = st.slider("Seuil de similarité", 0.0, 1.0, config.MIN_SIMILARITY, 0.01,
                        help="En dessous de ce score cosinus, un chunk est jugé non pertinent.")
    expand = st.toggle("Traduire la question en anglais pour la recherche", value=config.QUERY_TRANSLATION,
                       help="Le corpus est en anglais : la question est aussi cherchée dans sa traduction anglaise.")
    diagnostic = st.toggle("Mode diagnostic", value=False,
                           help="Affiche les chunks récupérés, leurs scores et le prompt envoyé au LLM.")
    if st.button("🗑️ Effacer l'historique", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# ---------------------------------------------------------------- rendering helpers
def render_sources(result: RAGAnswer):
    if result.insufficient or not result.sources:
        st.caption("Aucune source citée : information absente du corpus.")
        return
    st.markdown("**Sources :**")
    for c in result.sources:
        m = c.metadata
        st.markdown(f"- [{c.rank}] **{m['title']}** — {location(m)} "
                    f"(`{m['source']}`) · similarité {c.similarity:.2f} · [lien]({m['url']})")


def render_diagnostic(result: RAGAnswer):
    with st.expander(f"🔎 Diagnostic : Top-{len(result.retrieved)} chunks récupérés "
                     f"({result.seconds:.1f} s)", expanded=False):
        df = pd.DataFrame([{
            "rang": c.rank, "similarité": c.similarity,
            "retenu (≥ seuil)": "oui" if c in result.used_context else "non",
            "document": c.metadata["source"], "localisation": location(c.metadata),
            "requête": c.query,
            "chunk_id": c.chunk_id} for c in result.retrieved])
        st.dataframe(df, hide_index=True, use_container_width=True)
        for c in result.retrieved:
            st.markdown(f"**[{c.rank}] {c.chunk_id}** — {location(c.metadata)} — "
                        f"similarité {c.similarity:.3f}")
            st.text(c.text)
        if result.messages:
            st.markdown("**Prompt envoyé au LLM (dernier message) :**")
            st.code(result.messages[-1]["content"], language="text")
        else:
            st.info("Aucun chunk au-dessus du seuil : le LLM n'a pas été appelé.")


# ---------------------------------------------------------------- chat
st.title("Assistant documentaire RAG")
st.caption("Posez une question (français ou anglais) sur les LLM, le prompt engineering, "
           "les embeddings ou le Retrieval-Augmented Generation. "
           "Les réponses proviennent uniquement du corpus et citent leurs sources.")

if "history" not in st.session_state:
    st.session_state.history = []          # list of {"role", "content", "result"}

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("result"):
            render_sources(turn["result"])
            if diagnostic:
                render_diagnostic(turn["result"])

question = st.chat_input("Votre question…", disabled=stats is None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    llm_history = [{"role": t["role"], "content": t["content"]} for t in st.session_state.history]
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans le corpus et génération…"):
            result = answer_question(question, history=llm_history, top_k=top_k,
                                     min_similarity=min_sim, expand=expand)
        st.markdown(result.answer)
        render_sources(result)
        if diagnostic:
            render_diagnostic(result)
    st.session_state.history.append({"role": "user", "content": question})
    st.session_state.history.append({"role": "assistant", "content": result.answer,
                                     "result": result})
