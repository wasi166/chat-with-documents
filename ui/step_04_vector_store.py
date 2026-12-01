import time
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st

from rag import store
from rag.answer import SYSTEM_PROMPT, answer

HANDBOOK = Path(__file__).resolve().parents[1] / "data" / "handbook.md"

st.title("04 · Vector store")
st.caption("Chunks are embedded once at ingest time and stored in Postgres + pgvector; a question is one SQL query.")

with st.expander("How it works"):
    st.markdown(
        """
- **Indexing** (once per document): chunk → embed → store in the `chunks` table with a `vector(384)` column.
  A content hash makes re-ingesting an unchanged document free; a changed one is replaced in one transaction.
- **Querying** (every question): embed the question only, then
  `ORDER BY embedding <=> question LIMIT k`. `<=>` is cosine distance; score = 1 − distance.
- An **HNSW index** finds the nearest vectors without comparing against every row (approximate, but fast).

Chunking settings: Step 03's best, sentences up to 300 characters, split by headings, with contextual headers.
"""
    )

try:
    store.init_db()
    documents = store.list_documents()
except psycopg.OperationalError as error:
    st.error(
        f"Can't reach Postgres at `{store.DATABASE_URL}`. Start Postgres.app and check the port "
        f"in `DATABASE_URL` in `.env`.\n\n`{error}`"
    )
    st.stop()

# --- Documents ---------------------------------------------------------------
st.subheader("Documents in the database")
d1, d2 = st.columns(2)
with d1:
    if st.button("Ingest data/handbook.md", icon=":material/upload_file:"):
        status, start = None, time.perf_counter()
        with st.spinner("Chunking and embedding..."):
            status = store.ingest(HANDBOOK.read_text(), "handbook.md")
        st.session_state["step04_ingest"] = f"handbook.md: **{status}** in {(time.perf_counter() - start) * 1000:.0f} ms"
        st.rerun()
with d2:
    upload = st.file_uploader("Or add your own markdown file", type=["md", "txt"])
    if upload is not None and st.button("Ingest upload", icon=":material/add:"):
        start = time.perf_counter()
        with st.spinner("Chunking and embedding..."):
            status = store.ingest(upload.getvalue().decode("utf-8"), upload.name)
        st.session_state["step04_ingest"] = f"{upload.name}: **{status}** in {(time.perf_counter() - start) * 1000:.0f} ms"
        st.rerun()

if message := st.session_state.get("step04_ingest"):
    st.info(message)

if not documents:
    st.warning("The database is empty. Ingest the handbook to start.")
    st.stop()

st.dataframe(
    pd.DataFrame(
        {
            "Source": [d.source for d in documents],
            "Chunks": [d.chunk_count for d in documents],
            "Embedding model": [d.embedding_model for d in documents],
            "Ingested at": [d.ingested_at.strftime("%Y-%m-%d %H:%M:%S") for d in documents],
        }
    ),
    hide_index=True,
    width="stretch",
)
r1, r2 = st.columns([3, 1], vertical_alignment="bottom")
to_delete = r1.selectbox("Document", [d.source for d in documents])
if r2.button("Delete", icon=":material/delete:"):
    store.delete_document(to_delete)
    st.session_state["step04_ingest"] = f"{to_delete}: **deleted** (its chunks went with it, by cascade)"
    st.rerun()

# --- Search --------------------------------------------------------------------
st.subheader("Search")
q1, q2 = st.columns([3, 2])
with q1:
    question = st.text_input("Question", "Can I keep holiday days I didn't use?")
with q2:
    top_k = st.slider("Top k", 1, 10, 3)
    threshold = st.slider("Relevance threshold", 0.0, 1.0, 0.3, 0.05)

if question.strip():
    start = time.perf_counter()
    sources = store.search(question, top_k, threshold)
    st.caption(f"Search took {(time.perf_counter() - start) * 1000:.0f} ms (embed the question + one SQL query).")
    if sources:
        st.dataframe(
            pd.DataFrame(
                {
                    "Score": [s.score for s in sources],
                    "Source": [s.chunk.source for s in sources],
                    "Section": [s.chunk.section for s in sources],
                    "Text": [s.chunk.text for s in sources],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f")},
        )
    else:
        st.warning("No chunk passed the threshold.")

    with st.expander("See the SQL and Postgres's plan for it"):
        st.code(store.SEARCH_SQL.strip(), language="sql")
        st.code(store.explain_search(question, top_k), language=None)
        st.caption("`Index Scan using chunks_embedding_hnsw` means the HNSW index served the query.")

    if st.button("Ask the LLM", type="primary", icon=":material/send:"):
        with st.spinner("Asking the LLM..."):
            st.session_state["step04_result"] = answer(question, top_k=top_k, threshold=threshold)

result = st.session_state.get("step04_result")
if result is not None:
    st.caption(f"Answer to: {result.question}")
    if result.llm is None:
        st.warning(f"{result.text}  \nNo chunk passed the threshold, so the LLM was not called.")
    else:
        st.success(result.text)
        st.caption(
            f"Model: `{result.llm.model}` · Input tokens: {result.llm.input_tokens} · "
            f"Output tokens: {result.llm.output_tokens}"
        )
        with st.expander("See the exact prompt"):
            st.code(SYSTEM_PROMPT, language=None, wrap_lines=True)
            st.code(result.prompt, language=None, wrap_lines=True)
