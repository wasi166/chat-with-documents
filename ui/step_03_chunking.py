import html
from pathlib import Path

import pandas as pd
import streamlit as st

from rag.answer import SYSTEM_PROMPT, answer, retrieve
from rag.chunking import STRATEGIES, chunk_document
from rag.embeddings import count_tokens, max_tokens

HANDBOOK = Path(__file__).resolve().parents[1] / "data" / "handbook.md"
LIMIT = max_tokens()

st.title("03 · Chunking")
st.caption("Split a document into chunks, see where the cuts fall, and check what retrieval finds.")

with st.expander("How it works"):
    st.markdown(
        f"""
Whole documents can't be embedded: the model reads at most **{LIMIT} tokens** and silently drops the rest,
and one vector for many topics is too blurry to match a specific question. So the document is split into chunks,
and each chunk is embedded and retrieved on its own.

- **fixed**: cut every N characters (overlap in characters). Cuts mid-word.
- **sentence**: pack whole sentences up to N characters (overlap in whole sentences).
- **recursive**: paragraphs, then lines, then sentences, then words: the biggest unit that fits.
- **Split by headings**: split at markdown headings first, so a chunk never mixes two sections,
  and every chunk knows its section path.
- **Contextual headers**: embed `section path + text`, but show and send the plain text.

Things to look for: chunks starting mid-word (fixed), the highlighted overlap, red token counts above {LIMIT},
and how the retrieved chunks change when you toggle headings.
"""
    )

EXAMPLE_QUESTIONS = [
    "Can I keep holiday days I didn't use?",
    "Who is eligible for parental leave?",
    "Will the company pay for my visa?",
    "What should I do about error ERR-4031?",
    "How much can a hotel in Tokyo cost?",
    "How long is the notice period during probation?",
]

# --- Controls ----------------------------------------------------------------
with st.expander("Document (data/handbook.md, editable)"):
    document = st.text_area("Markdown", HANDBOOK.read_text(), height=320, label_visibility="collapsed")

c1, c2, c3 = st.columns(3)
with c1:
    strategy = st.selectbox("Strategy", STRATEGIES, index=STRATEGIES.index("sentence"))
    max_chars = st.slider("Max chunk size (characters)", 100, 2000, 300, 50)
with c2:
    if strategy == "fixed":
        overlap = st.slider("Overlap (characters)", 0, max_chars // 2, max_chars // 5, 10)
    elif strategy == "sentence":
        overlap = st.slider("Overlap (sentences)", 0, 3, 1)
    else:
        overlap = None
        st.caption("The recursive splitter has no overlap.")
with c3:
    by_headings = st.toggle("Split by headings", value=True)
    contextual_headers = st.toggle(
        "Contextual headers", value=True, disabled=not by_headings,
        help="Embed the section path together with the chunk text.",
    )
    contextual_headers = contextual_headers and by_headings

if not document.strip():
    st.info("Add some text to the document.")
    st.stop()

chunks = chunk_document(document, "handbook.md", strategy, max_chars, overlap, by_headings)
tokens = [count_tokens(c.embedding_text if contextual_headers else c.text) for c in chunks]

# --- Stats -------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Chunks", len(chunks))
m2.metric("Average size", f"{sum(len(c.text) for c in chunks) / len(chunks):.0f} chars")
m3.metric("Largest", f"{max(tokens)} tokens")
m4.metric(f"Truncated (> {LIMIT} tokens)", sum(t > LIMIT for t in tokens))

# --- Retrieval ---------------------------------------------------------------
st.subheader("Ask")
q1, q2 = st.columns([3, 2])
with q1:
    example = st.selectbox("Example question", EXAMPLE_QUESTIONS)
    question = st.text_input("Question", value=example)
with q2:
    top_k = st.slider("Top k", 1, min(10, len(chunks)), min(3, len(chunks)))
    threshold = st.slider("Relevance threshold", 0.0, 1.0, 0.3, 0.05)

retrieved = retrieve(question, chunks, top_k, threshold, contextual_headers) if question.strip() else []
retrieved_ids = {s.chunk.index for s in retrieved}
if retrieved:
    st.dataframe(
        pd.DataFrame(
            {
                "Chunk": [f"#{s.chunk.index}" for s in retrieved],
                "Score": [s.score for s in retrieved],
                "Section": [s.chunk.section or "(none)" for s in retrieved],
                "Text": [s.chunk.text for s in retrieved],
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.3f")},
    )
elif question.strip():
    st.warning("No chunk passed the threshold.")

# Retrieval is free (local); the LLM call is not, so it waits for the button.
if st.button("Ask the LLM", type="primary", icon=":material/send:", disabled=not question.strip()):
    with st.spinner("Asking the LLM..."):
        st.session_state["step03_result"] = answer(question, chunks, top_k, threshold, contextual_headers)

result = st.session_state.get("step03_result")
if result is not None:
    st.caption(f"Answer to: {result.question} (from the settings at the time it was asked)")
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


# --- Chunk viewer ------------------------------------------------------------
def shared_prefix_with_previous(previous: str, current: str) -> int:
    """Length of the longest start of `current` that is also the end of `previous`."""
    for k in range(min(len(previous), len(current)), 9, -1):  # ignore overlaps under 10 chars
        if previous.endswith(current[:k]):
            return k
    return 0


st.subheader("Chunks")
st.caption("Highlighted: text repeated from the previous chunk (overlap). ★ = retrieved for the question above.")
for i, (chunk, n_tokens) in enumerate(zip(chunks, tokens)):
    k = shared_prefix_with_previous(chunks[i - 1].text, chunk.text) if i else 0
    body = f"<mark>{html.escape(chunk.text[:k])}</mark>{html.escape(chunk.text[k:])}" if k else html.escape(chunk.text)
    token_label = f":red[**{n_tokens} tokens, truncated**]" if n_tokens > LIMIT else f"{n_tokens} tokens"
    star = "★ " if chunk.index in retrieved_ids else ""
    with st.container(border=True):
        st.markdown(
            f"{star}**#{chunk.index}** · {chunk.section or '(no section)'} · {len(chunk.text)} chars · {token_label}"
        )
        st.markdown(f"<div style='white-space: pre-wrap; font-size: 0.9em'>{body}</div>", unsafe_allow_html=True)
