import time
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import evaluation as ev
from rag.answer import retrieve
from rag.chunking import chunk_document
from rag.rerank import rerank
from rag.store import CHUNK_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["handbook.md", "it_error_codes.md"]
METHODS = {
    "hybrid weighted": {"mode": "hybrid", "fusion": "weighted"},
    "hybrid rrf": {"mode": "hybrid", "fusion": "rrf"},
    "dense": {"mode": "dense"},
}
EXAMPLES = [
    "Can I claim a beer with dinner on a work trip?",
    "If I quit, do I get money for time off I never took?",
    "I keep getting error 6104, what is it?",
    "Will the company pay for my visa?",
    "How do I fix ERR-6201?",
    "Can I keep holiday days I didn't use?",
    "What does ERR-6420 mean?",
]

st.title("07 · Reranking")
st.caption("Search picks a few candidates; a cross-encoder reads each one together with the question and reorders them. "
           "No LLM calls. The first run downloads a 91 MB model.")

with st.expander("How it works"):
    st.markdown(
        """
- **Search** turns the question and each chunk into vectors *separately*. It's fast, because chunk vectors are made in advance.
- **The reranker** reads the question and one chunk *together*, so it can link "didn't use" to "carried over".
  It's slow, because nothing can be prepared, so it only sees the best candidates.
- **It can only reorder.** If search misses the right chunk, the reranker can't bring it back: try 3 candidates.
- **Its score is only for ordering.** It runs from about −11 to +11, and right answers can be very negative.
  It can't tell you that the answer isn't in the documents.
"""
    )


@st.cache_data(show_spinner=False)
def corpus():
    documents = {s: (ROOT / "data" / s).read_text() for s in SOURCES}
    return documents, [c for s, text in documents.items() for c in chunk_document(text, s, **CHUNK_OPTIONS)]


documents, chunks = corpus()

# --- Try a question -------------------------------------------------------------------
st.subheader("Try a question")
example = st.selectbox("Examples", EXAMPLES)
question = st.text_input("Question", value=example)
c1, c2, c3 = st.columns(3)
method = c1.selectbox("Search method", list(METHODS))
candidates = c2.slider("Candidates", 3, 50, 20)
top_k = c3.slider("Keep for the LLM (top k)", 1, 10, 3)

if question.strip():
    with st.spinner("Searching and reranking..."):
        found = retrieve(question, chunks, candidates, threshold=-1.0, **METHODS[method])
        start = time.perf_counter()
        reranked = rerank(question, found, top_k=len(found))
        elapsed = (time.perf_counter() - start) * 1000
    was = {(s.chunk.source, s.chunk.index): r for r, s in enumerate(found, 1)}

    rows = []
    for now, s in enumerate(reranked, 1):
        before = was[(s.chunk.source, s.chunk.index)]
        move = before - now
        rows.append({
            "Now #": now, "Was #": before,
            "Moved": f"▲ {move}" if move > 0 else f"▼ {-move}" if move < 0 else "–",
            "Rerank score": s.rerank_score, "Cosine": s.score,
            "To the LLM": now <= top_k,
            "Section": s.chunk.section.split(" > ")[-1], "Text": s.chunk.text,
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={"Rerank score": st.column_config.NumberColumn(format="%.2f"),
                       "Cosine": st.column_config.NumberColumn(format="%.2f")},
    )
    st.caption(f"Reranked {len(found)} chunks in {elapsed:.0f} ms (slower the first time, while the model loads). "
               "No threshold is applied here, so every candidate is shown.")

# --- The golden questions ------------------------------------------------------------------
st.subheader("Before and after on the golden questions")


@st.cache_data(show_spinner="Reranking every question...")
def compare(which: str, split: str, n: int, k: int):
    questions = []
    if which != "hard":
        questions += ev.load_golden(documents)
    if which != "earlier":
        questions += ev.load_golden(documents, ev.GOLDEN_HARD_PATH)
    questions = [g for g in questions if g.answerable and split in ("all", g.split)]
    summary, moved = [], []
    for name, options in METHODS.items():
        old = ev.rank(questions, chunks, **options)
        new = ev.rerank_rankings(questions, old, n)
        scores = {}
        for label, ranked in (("before", old), ("after", new)):
            scores[f"hit@1 {label}"] = ev.evaluate_retrieval(questions, ranked, 1)[0]["hit"]
            scores[f"recall@{k} {label}"] = ev.evaluate_retrieval(questions, ranked, k)[0]["recall"]
        summary.append({"Search method": name, **dict(sorted(scores.items(), key=lambda x: (x[0][:4], "after" in x[0])))})
        for g, a, b in zip(questions, old, new):
            facts = [ev.norm(e) for e in g.evidence]
            ranks = [next((r for r, (c, _) in enumerate(x, 1) if any(f in ev.norm(c.text) for f in facts)), None) for x in (a, b)]
            if ranks[0] != ranks[1]:
                better = (ranks[1] or 999) < (ranks[0] or 999)
                moved.append({"Search method": name, "": "better" if better else "worse", "Question": g.question,
                              "Right chunk was #": str(ranks[0] or "not found"), "now #": str(ranks[1] or "not a candidate")})
    return len(questions), pd.DataFrame(summary), pd.DataFrame(moved)


c1, c2, c3, c4 = st.columns(4)
which = c1.selectbox("Question set", ["earlier + hard", "earlier", "hard"])
split = c2.selectbox("Split", ["all", "dev", "test"])
n = c3.select_slider("Candidates", [3, 5, 10, 20, 50], 20, key="golden-n")
k = c4.slider("Top k", 2, 10, 3, key="golden-k")
count, summary, moved = compare(which, split, n, k)
st.dataframe(summary, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in summary.columns[1:]})
st.caption(f"{count} answerable questions. With few questions, one is worth several points.")
if len(moved):
    st.markdown("**Questions whose right chunk moved**")
    chosen = moved[moved["Search method"] == method].drop(columns="Search method")
    st.dataframe(chosen, hide_index=True, width="stretch")
    st.caption(f"For the search method chosen above ({method}).")
