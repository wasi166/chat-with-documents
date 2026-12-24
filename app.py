"""Entry point for the UI. Run with:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Chat with Documents", page_icon=":material/forum:", layout="wide")

pages = {
    "Overview": [
        st.Page("ui/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Build steps": [
        st.Page("ui/step_01_embeddings.py", title="01 · Embeddings", icon=":material/scatter_plot:"),
        st.Page("ui/step_02_rag_answers.py", title="02 · RAG answers", icon=":material/auto_awesome:"),
        st.Page("ui/step_03_chunking.py", title="03 · Chunking", icon=":material/content_cut:"),
        st.Page("ui/step_04_vector_store.py", title="04 · Vector store", icon=":material/database:"),
        st.Page("ui/step_05_evaluation.py", title="05 · Evaluation", icon=":material/checklist:"),
        st.Page("ui/step_06_hybrid_search.py", title="06 · Hybrid search", icon=":material/join_inner:"),
        st.Page("ui/step_07_reranking.py", title="07 · Reranking", icon=":material/swap_vert:"),
        st.Page("ui/step_08_api.py", title="08 · API and streaming", icon=":material/stream:"),
        st.Page("ui/step_09_chat.py", title="09 · Chat with follow-ups", icon=":material/chat:"),
        st.Page("ui/step_10_app.py", title="10 · The full app", icon=":material/lock:"),
    ],
}

st.navigation(pages).run()
