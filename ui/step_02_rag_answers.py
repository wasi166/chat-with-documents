import os

import pandas as pd
import streamlit as st

from rag.answer import SYSTEM_PROMPT, answer
from rag.chunking import chunks_from_lines
from rag.llm import BACKEND, DEFAULT_EFFORT, DEFAULT_MODEL

st.title("02 · Retrieval-augmented answers")
if BACKEND == "api":
    generator = f"`{DEFAULT_MODEL}` via the Anthropic API, effort `{DEFAULT_EFFORT}`"
else:
    generator = f"`{DEFAULT_MODEL}` via Claude Code (`claude -p`, your subscription)"
st.caption(f"Retriever: `all-MiniLM-L6-v2` (local) · Generator: {generator}")

with st.expander("How it works"):
    st.markdown(
        """
1. **Retrieve**: rank the passages by similarity to the question (step 01), keep the top k above the threshold.
2. **Augment**: number those passages and put them in the prompt next to the question.
3. **Generate**: the LLM answers using only those passages and cites them as `[1]`, `[2]`.

If no passage passes the threshold, the LLM is never called and the answer is "I don't know".

Things to look for: citations that match the sources, answers that combine two passages,
and "I don't know" for questions the passages don't answer, even when they look related.
"""
    )

if BACKEND == "api" and not os.environ.get("ANTHROPIC_API_KEY"):
    st.error(
        "`ANTHROPIC_API_KEY` is not set. Add it to `.env`, or set `LLM_BACKEND=claude-code` "
        "to use your Claude subscription, then restart the app."
    )
    st.stop()

DEFAULT_PASSAGES = """Employees receive 16 weeks of paid parental leave after 6 months of service.
Travel expenses must be submitted within 30 days with original receipts.
Remote employees can claim up to $500 per year for home office equipment.
Contractors are not eligible for company health insurance.
Error code ERR-4012 means the VPN certificate has expired.
Full-time employees accrue 20 days of paid vacation per calendar year.
Unused vacation days can be carried over, up to a maximum of 5 days.
Employees can work remotely up to 3 days per week with manager approval.
Meal expenses during travel are reimbursed up to $75 per day.
The notice period for resignation is 4 weeks for all permanent staff."""

EXAMPLE_QUESTIONS = [
    "How many weeks of parental leave do we get?",
    "Do freelancers get medical cover?",
    "Can I keep my unused vacation days, and how many?",
    "How many sick days do I get per year?",
    "What is the capital of France?",
]

left, right = st.columns([3, 2], gap="large")

with left:
    passages_text = st.text_area("Passages (your documents), one per line", DEFAULT_PASSAGES, height=260)
    passages = [line.strip() for line in passages_text.splitlines() if line.strip()]

with right:
    example = st.selectbox("Example question", EXAMPLE_QUESTIONS)
    question = st.text_input("Question", value=example)
    top_k = st.slider("Top k (passages sent to the LLM)", 1, max(len(passages), 1), min(3, max(len(passages), 1)))
    threshold = st.slider("Relevance threshold", 0.0, 1.0, 0.3, 0.05)
    ask = st.button("Ask", type="primary", icon=":material/send:")

if not passages or not question.strip():
    st.info("Add at least one passage and a question.")
    st.stop()

# Only call the LLM when the button is pressed: every call costs money.
if ask:
    with st.spinner("Retrieving passages and asking the LLM..."):
        st.session_state["step02_result"] = answer(question, chunks_from_lines(passages_text), top_k=top_k, threshold=threshold)

result = st.session_state.get("step02_result")
if result is None:
    st.info("Pick a question and press **Ask**.")
    st.stop()

st.subheader("Answer")
st.caption(f"Question: {result.question}")
if result.llm is None:
    st.warning(f"{result.text}  \nNo passage passed the threshold, so the LLM was not called.")
else:
    st.success(result.text)
    st.caption(
        f"Backend: `{result.llm.backend}` · Model: `{result.llm.model}` · Input tokens: {result.llm.input_tokens} · "
        f"Output tokens: {result.llm.output_tokens} · Stop reason: `{result.llm.stop_reason}`"
    )

if result.sources:
    st.subheader("Sources sent to the LLM")
    st.dataframe(
        pd.DataFrame(
            {
                "Cite as": [f"[{i}]" for i in range(1, len(result.sources) + 1)],
                "Score": [s.score for s in result.sources],
                "Passage": [s.chunk.text for s in result.sources],
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f"),
        },
    )

with st.expander("See the exact prompt"):
    st.markdown("**System prompt** (the rules, same for every question)")
    st.code(SYSTEM_PROMPT, language=None, wrap_lines=True)
    st.markdown("**User message** (passages + question, built per question)")
    st.code(result.prompt or "(LLM not called)", language=None, wrap_lines=True)
