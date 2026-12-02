import json
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import evaluation as ev
from rag.chunking import STRATEGIES, chunk_document
from rag.store import CHUNK_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "steps" / "05_evaluation" / "results" / "answers.json"
handbook = (ROOT / "data" / "handbook.md").read_text()
golden = ev.load_golden(handbook)

st.title("05 · Evaluation")
st.caption(f"{len(golden)} golden questions about data/handbook.md. Retrieval is scored for free; answers need the LLM.")

with st.expander("How it works"):
    st.markdown(
        """
- Each golden question stores **evidence phrases** from the document, so any chunking can be scored with it.
- **hit**: any evidence found · **recall**: share of the evidence found · **precision**: share of useful chunks ·
  **MRR**: mean of 1 / rank of the first useful chunk.
- **dev** questions are for tuning; **test** questions are for a final check. Don't tune on test.
- Answers: code checks abstention and citations, an LLM judge checks correctness and faithfulness.
"""
    )

# --- Retrieval -------------------------------------------------------------------
st.subheader("Retrieval")


@st.cache_data(show_spinner="Scoring retrieval...")
def score(strategy: str, size: int, by_headings: bool, headers: bool, split: str, k: int):
    questions = [g for g in ev.load_golden(handbook) if g.split == split]
    chunks = chunk_document(handbook, "handbook.md", strategy, size, by_headings=by_headings)
    rankings = ev.rank(questions, chunks, headers)
    average, per_question = ev.evaluate_retrieval(questions, rankings, k)
    sweep = ev.threshold_sweep(questions, rankings, k, [i / 20 for i in range(13)])
    top = {
        g.id: [{"Score": s, "Section": c.section or "(none)", "Text": c.text} for c, s in ranked[:k]]
        for g, ranked in zip(questions, rankings)
    }
    return len(chunks), average, per_question, sweep, top


c1, c2, c3 = st.columns(3)
with c1:
    split = st.selectbox("Questions", ["dev", "test"])
    k = st.slider("Top k", 1, 10, 3)
with c2:
    strategy = st.selectbox("Strategy", STRATEGIES, index=STRATEGIES.index(CHUNK_OPTIONS["strategy"]))
    size = st.slider("Max chunk size (characters)", 100, 1500, CHUNK_OPTIONS["max_chars"], 50)
with c3:
    by_headings = st.toggle("Split by headings", value=True)
    headers = st.toggle("Contextual headers", value=True, disabled=not by_headings) and by_headings

n_chunks, average, per_question, sweep, top = score(strategy, size, by_headings, headers, split, k)
for column, (label, value) in zip(
    st.columns(5),
    [("Chunks", str(n_chunks)), (f"Hit@{k}", f"{average['hit']:.2f}"), (f"Recall@{k}", f"{average['recall']:.2f}"),
     (f"Precision@{k}", f"{average['precision']:.2f}"), ("MRR", f"{average['rr']:.2f}")],
):
    column.metric(label, value)

questions = {g.id: g for g in golden if g.split == split}
st.dataframe(
    pd.DataFrame(
        [
            {"Id": i, "Type": questions[i].type, "Question": questions[i].question,
             "Recall": m["recall"], "Precision": m["precision"], "1/rank": m["rr"]}
            for i, m in per_question.items()
        ]
    ),
    hide_index=True,
    width="stretch",
)

chosen = st.selectbox("Look at one question", list(questions), format_func=lambda i: f"{i} · {questions[i].question}")
st.caption("Evidence: " + (" · ".join(questions[chosen].evidence) or "none (unanswerable)"))
st.dataframe(pd.DataFrame(top[chosen]), hide_index=True, width="stretch")

st.markdown("**Threshold:** recall should stay high while unanswerable questions are kept out.")
st.line_chart(pd.DataFrame(sweep).set_index("threshold"), x_label="threshold", y_label="share of questions")

# --- Answers -----------------------------------------------------------------------
st.subheader("Answers")
st.caption("Runs all 30 questions with the current settings (k=3, threshold 0.3): up to about 54 LLM calls, 3 minutes or so.")
sure = st.checkbox("I understand this uses my LLM quota and replaces the saved run")
if st.button("Run the answer evaluation", disabled=not sure, icon=":material/play_arrow:"):
    chunks = chunk_document(handbook, "handbook.md", **CHUNK_OPTIONS)
    rows, bar = [], st.progress(0.0)
    RESULTS.parent.mkdir(exist_ok=True)
    for i, g in enumerate(golden, 1):
        rows.append(ev.evaluate_answer(g, chunks))
        RESULTS.write_text(json.dumps(rows, indent=2))
        bar.progress(i / len(golden), text=g.question)

if not RESULTS.exists():
    st.info("No saved run yet. Run it here, or with `python steps/05_evaluation/evaluate.py --answers`.")
    st.stop()

rows = json.loads(RESULTS.read_text())
table = []
for metric, (passed, total) in ev.summarize(rows).items():
    low, high = ev.wilson(passed, total)
    table.append({"Metric": metric, "Count": f"{passed}/{total}", "95% interval": f"{low:.0%} to {high:.0%}"})
st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
st.dataframe(
    pd.DataFrame(
        [
            {"Id": r["id"], "Split": r["split"], "Type": r["type"], "Result": ev.failure_kind(r) or "ok",
             "Question": r["question"], "Answer": r.get("answer", r["error"]), "Judge": r.get("reason", "")}
            for r in rows
        ]
    ),
    hide_index=True,
    width="stretch",
)
