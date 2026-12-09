from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from rag import evaluation as ev
from rag.chunking import chunk_document
from rag.embeddings import embed
from rag.hybrid import min_max, rrf, weighted
from rag.keyword import BM25
from rag.store import CHUNK_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["handbook.md", "it_error_codes.md"]
EXAMPLES = [
    "What does ERR-6410 mean?",
    "I keep getting error 6104, what is it?",
    "ERR-4031",
    "If I quit, do I get money for time off I never took?",
    "Do freelancers get medical cover?",
    "Nothing I send to the printer comes out. What's wrong?",
]

st.title("06 · Hybrid search")
st.caption("Dense search (meaning) and BM25 (words) side by side, and the two ways to merge them. "
           f"Searches {' and '.join(SOURCES)} together, in memory. No LLM calls.")

with st.expander("How it works"):
    st.markdown(
        """
- **Dense** compares meaning. It's good with paraphrases, but to the model `ERR-6140` and `ERR-6104` look almost the same.
- **BM25** compares words: for each question word in a chunk, it adds **rarity** (rare words weigh more)
  × **mentions** (levelled off) × a **short-chunk bonus**. It's exact on codes and blind to synonyms.
- The two scores are on different scales (cosine is at most 1, BM25 has no limit), so they're merged in one of two ways:
  - **RRF** uses positions only: `1/(60 + dense rank) + 1/(60 + BM25 rank)`. No tuning, but a chunk only one list
    found loses to chunks both lists found.
  - **Weighted** rescales each list to 0–1 and adds `dense + weight × BM25`. It keeps *how much* better a chunk is,
    but needs a weight tuned on your own questions (0.25 was best here).
"""
    )


@st.cache_resource(show_spinner="Chunking and embedding both documents...")
def corpus():
    documents = {s: (ROOT / "data" / s).read_text() for s in SOURCES}
    chunks = [c for s, text in documents.items() for c in chunk_document(text, s, **CHUNK_OPTIONS)]
    texts = [c.embedding_text for c in chunks]
    return documents, chunks, embed(texts), BM25(texts)


documents, chunks, vectors, bm25 = corpus()


def label(i: int) -> str:
    return chunks[i].section.split(" > ")[-1]


# --- Try a question ------------------------------------------------------------------
st.subheader("Try a question")
example = st.selectbox("Examples", EXAMPLES)
question = st.text_input("Question", value=example)
c1, c2, c3 = st.columns(3)
with c1:
    fusion = st.radio("Fusion", ["weighted", "rrf"], horizontal=True)
    top_k = st.slider("Rows to show", 3, 10, 5)
with c2:
    default_weight = 0.25 if fusion == "weighted" else 1.0
    weight = st.slider("BM25 weight", 0.0, 2.0, default_weight, 0.05, key=f"weight-{fusion}")
with c3:
    rrf_k = st.slider("RRF k", 1, 100, 60, disabled=fusion != "rrf")

if question.strip():
    sims = vectors @ embed([question])[0]
    dense = [(int(i), float(sims[i])) for i in np.argsort(-sims)]
    keyword = bm25.rank(question)
    if fusion == "rrf":
        fused = rrf([[i for i, _ in dense], [i for i, _ in keyword]], rrf_k, [1.0, weight])
    else:
        fused = weighted(dense, keyword, weight)

    dense_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
    keyword_rank = {i: r for r, (i, _) in enumerate(keyword, 1)}

    st.markdown(f"BM25 searches for: `{'`, `'.join(bm25.question_words(question)) or '(nothing)'}`")
    columns = st.columns(3)
    for column, title, ranked, fmt in [
        (columns[0], "Dense (cosine)", dense, "{:.3f}"),
        (columns[1], "BM25", keyword, "{:.2f}"),
        (columns[2], f"Hybrid ({fusion})", fused, "{:.4f}" if fusion == "rrf" else "{:.2f}"),
    ]:
        with column:
            st.markdown(f"**{title}**")
            rows = [{"#": r, "Score": fmt.format(s), "Section": label(i), "Text": chunks[i].text}
                    for r, (i, s) in enumerate(ranked[:top_k], 1)]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.info("No chunk shares a word with the question.")

    st.markdown("**How each hybrid score was worked out**")
    d01, k01 = min_max(dense), min_max(keyword)
    rows = []
    for r, (i, s) in enumerate(fused[:top_k], 1):
        dr, kr = dense_rank[i], keyword_rank.get(i)
        if fusion == "rrf":
            sum_ = f"1/({rrf_k}+{dr})" + (f" + {weight:g}/({rrf_k}+{kr})" if kr else " + 0 (not in BM25)")
        else:
            sum_ = f"{d01[i]:.2f} + {weight:g} × {k01.get(i, 0.0):.2f}"
        rows.append({"Hybrid #": r, "Dense #": dr, "BM25 #": kr or "none", "Calculation": sum_,
                     "Score": round(s, 4), "Section": label(i)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if keyword:
        st.markdown("**Why BM25 ranked its top chunk first** (each word: rarity × mentions × length)")
        top = keyword[0][0]
        parts = bm25.contributions(question, top)
        st.dataframe(
            pd.DataFrame([{"Word": w, "Rarity (IDF)": round(bm25.idf[w], 2), "Mentions": bm25.counts[top][w],
                           "Adds": round(v, 2)} for w, v in parts.items()]),
            hide_index=True,
        )
        st.caption(f"{label(top)}: {len(chunks[top].text)} characters, {bm25.lengths[top]:.0f} words "
                   f"(average {bm25.avg_length:.0f}). Longer than average lowers every word's share.")

# --- The golden set ----------------------------------------------------------------------
st.subheader("Scores on the golden set")

METHODS = {
    "dense": {"mode": "dense"},
    "keyword (BM25)": {"mode": "keyword"},
    "hybrid rrf": {"mode": "hybrid", "fusion": "rrf"},
    "hybrid weighted": {"mode": "hybrid", "fusion": "weighted"},
}


@st.cache_data(show_spinner="Scoring every method...")
def golden_scores(split: str, k: int):
    questions = [g for g in ev.load_golden(documents) if split == "all" or g.split == split]
    summary, by_type = [], {}
    for name, options in METHODS.items():
        rankings = ev.rank(questions, chunks, **options)
        at1, _ = ev.evaluate_retrieval(questions, rankings, 1)
        atk, per = ev.evaluate_retrieval(questions, rankings, k)
        summary.append({"Method": name, "hit@1": at1["hit"], f"recall@{k}": atk["recall"], "MRR": atk["rr"],
                        "Missed": ", ".join(i for i, m in per.items() if m["recall"] < 1)})
        for g in questions:
            if g.answerable:
                by_type.setdefault(g.type, {})[name] = by_type.get(g.type, {}).get(name, 0) + per[g.id]["recall"]
    counts = {t: sum(g.type == t and g.answerable for g in questions) for t in by_type}
    types = pd.DataFrame({t: {m: v / counts[t] for m, v in row.items()} for t, row in by_type.items()}).T
    types.insert(0, "questions", pd.Series(counts))
    return pd.DataFrame(summary), types


c1, c2 = st.columns(2)
with c1:
    split = st.selectbox("Questions", ["dev", "test", "all"])
with c2:
    k = st.slider("Top k", 1, 10, 3, key="golden-k")
summary, types = golden_scores(split, k)
st.dataframe(summary, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("hit@1", f"recall@{k}", "MRR")})
st.markdown(f"**recall@{k} by question type**")
st.dataframe(types.style.format("{:.2f}", subset=list(METHODS)), width="stretch")
st.caption("The weighted fusion's BM25 weight (0.25) was chosen on dev. Step 05's numbers used the handbook alone; "
           "here the error-code document competes too.")
