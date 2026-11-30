import pandas as pd
import streamlit as st

from rag.embeddings import DEFAULT_MODEL, embed, search, similarity

st.title("01 · Embeddings and similarity search")
st.caption(f"Model: `{DEFAULT_MODEL}` (runs locally, no API key)")

with st.expander("How it works"):
    st.markdown(
        """
1. Every passage is turned into a vector (a list of numbers) by an embedding model.
2. The question is embedded with the **same** model.
3. Passages are ranked by **cosine similarity** to the question: 1.0 = same meaning, ~0 = unrelated.

Things to look for: matches on meaning without shared words, low scores when nothing is
relevant (search still returns results), and how exact codes like `ERR-4012` behave.
"""
    )

DEFAULT_PASSAGES = """Employees receive 16 weeks of paid parental leave after 6 months of service.
The office Wi-Fi password is rotated on the first Monday of every month.
Travel expenses must be submitted within 30 days with original receipts.
Remote employees can claim up to $500 per year for home office equipment.
Annual performance reviews take place every December.
Contractors are not eligible for company health insurance.
Error code ERR-4012 means the VPN certificate has expired."""

EXAMPLE_QUESTIONS = [
    "Do freelancers get medical cover?",
    "How much time off do new parents get?",
    "Can I expense a desk for working from home?",
    "What does ERR-4012 mean?",
    "What is the capital of France?",
]

# --- Search -------------------------------------------------------------------

st.subheader("Search the passages")

left, right = st.columns([3, 2], gap="large")

with left:
    passages_text = st.text_area("Passages, one per line", DEFAULT_PASSAGES, height=230)
    passages = [line.strip() for line in passages_text.splitlines() if line.strip()]

with right:
    example = st.selectbox("Example question", EXAMPLE_QUESTIONS)
    question = st.text_input("Question", value=example)
    top_k = st.slider("Top k", 1, max(len(passages), 1), min(3, max(len(passages), 1)))
    threshold = st.slider(
        "Relevance threshold (experiment with this)", 0.0, 1.0, 0.3, 0.05,
        help="Scores below this are treated as 'not relevant'. Real systems need one, "
        "because search always returns something.",
    )

if not passages or not question.strip():
    st.info("Add at least one passage and a question.")
    st.stop()

with st.spinner("Embedding passages and question..."):
    results = search(question, passages, top_k=len(passages))

top = results[:top_k]
relevant = [r for r in top if r.score >= threshold]

if relevant:
    st.success(f"Best match ({relevant[0].score:.3f}): {relevant[0].text}")
else:
    st.warning("No passage passes the threshold: the system should answer \"I don't know\".")

st.dataframe(
    pd.DataFrame(
        {
            "Rank": [r.rank for r in results],
            "Score": [r.score for r in results],
            "In top k": [r.rank <= top_k for r in results],
            "Above threshold": [r.score >= threshold for r in results],
            "Passage": [r.text for r in results],
        }
    ),
    hide_index=True,
    width="stretch",
    column_config={
        "Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f"),
    },
)

with st.expander("Look inside the question vector"):
    vector = embed([question])[0]
    st.write(f"Dimensions: **{len(vector)}** · Length (norm): **{float((vector ** 2).sum() ** 0.5):.3f}**")
    st.write("First 10 numbers:")
    st.code(", ".join(f"{v:.4f}" for v in vector[:10]))
    st.caption("No single number means anything readable; meaning is in the direction of the whole vector.")

# --- Compare two sentences -----------------------------------------------------

st.divider()
st.subheader("Compare two sentences")

c1, c2 = st.columns(2)
sentence_a = c1.text_input("Sentence A", "How do I reset my password?")
sentence_b = c2.text_input("Sentence B", "I forgot my login credentials.")

if sentence_a.strip() and sentence_b.strip():
    st.metric("Cosine similarity", f"{similarity(sentence_a, sentence_b):.3f}")
