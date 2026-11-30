import streamlit as st

st.title("Chat with Documents")
st.write(
    "Ask questions in plain language and get answers grounded in your documents, "
    "with citations to the source passages. The system is built in steps; "
    "each step has its own page in the sidebar where you can try it out."
)

st.subheader("Roadmap")

ROADMAP = [
    ("01", "Embeddings and similarity search", True),
    ("02", "Retrieval-augmented answers with an LLM", False),
    ("03", "Document chunking", False),
    ("04", "Vector storage with Postgres + pgvector", False),
    ("05", "Evaluation with a golden question set", False),
    ("06", "Hybrid search (dense + BM25 with RRF)", False),
    ("07", "Reranking", False),
    ("08", "API with streaming responses", False),
    ("09", "Conversation history and follow-up questions", False),
    ("10", "Permissions, uploads and the full app", False),
]

for number, title, done in ROADMAP:
    icon = ":material/check_circle:" if done else ":material/radio_button_unchecked:"
    st.markdown(f"{icon} **{number}** · {title}")
