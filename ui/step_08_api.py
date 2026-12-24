import json
import os
import time

import httpx2
import pandas as pd
import streamlit as st

from api.client import login

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8010")
EXAMPLES = [
    "If I quit, do I get money for time off I never took?",
    "When can I take parental leave, and how much notice must I give?",
    "What does ERR-6104 mean and how do I fix it?",
    "Which costs are reimbursed on a business trip, and which never are?",
    "Who won the 2018 World Cup?",
]

st.title("08 · API and streaming")
st.caption("This page imports nothing from rag/. It only sends HTTP requests to the API, as any other app could.")

with st.expander("How it works"):
    st.markdown(
        """
- The **API** (`api/main.py`) takes a question as JSON and returns the answer. Bad requests get a 422 and never reach the LLM.
- **Streaming** sends the answer as *Server-Sent Events* over one open connection: first `sources`, then many `token`
  events, then `done` (or `error`). The total time is about the same, but you see something much earlier.
- A piece can cut a citation in half (`[` … `1]`), so citations are checked only when the text is complete.
- If you stop or leave, the server stops the LLM.
"""
    )


def read_events(response):
    """Yield (event, data) as each Server-Sent Event arrives."""
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            yield event, json.loads(line[6:])


def plain_dollars(text: str) -> str:
    return text.replace("$", "\\$")  # Streamlit would read $...$ as a formula


def show_sources(sources: list[dict]) -> None:
    if not sources:
        st.info("No passage was similar enough, so no LLM was called.")
        return
    st.dataframe(
        pd.DataFrame([{"#": s["n"], "Document": s["document"], "Section": s["section"].split(" > ")[-1],
                       "Cosine": s["score"], "Rerank": s["rerank_score"], "Text": s["text"]} for s in sources]),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("Cosine", "Rerank")},
    )


# --- Is the API running? ---------------------------------------------------------------
try:
    health = httpx2.get(f"{API_URL}/health", timeout=5).json()
    if "llm_backend" not in health:
        raise ValueError("another program is using this port")
except (httpx2.TransportError, ValueError):  # ValueError also covers a reply that isn't JSON
    st.error(f"The API isn't running at {API_URL}. Start it in a second terminal, from the project folder:")
    st.code(".venv/bin/uvicorn api.main:app --port 8010", language="bash")
    st.stop()
if not health["database"]:
    st.error("The API is running but can't reach Postgres. Start Postgres.app and reload this page.")
    st.stop()
st.success(f"API running at {API_URL} (LLM backend: {health['llm_backend']}). Test page: {API_URL}/docs")

# Since Step 10 the API needs a login: this page uses the demo account "sara".
try:
    if "demo_headers" not in st.session_state or httpx2.get(
            f"{API_URL}/me", headers=st.session_state.demo_headers, timeout=10).status_code != 200:
        st.session_state.demo_headers = login(API_URL)
except RuntimeError as error:
    st.error(str(error))
    st.stop()
HEADERS = st.session_state.demo_headers

# --- Ask ------------------------------------------------------------------------------------
example = st.selectbox("Examples", EXAMPLES)
question = st.text_input("Question", value=example, max_chars=1000)
c1, c2 = st.columns(2)
top_k = c1.slider("Passages for the LLM (top k)", 1, 10, 3)
streaming = c2.toggle("Stream the answer", value=True, help="Off: POST /ask. On: POST /ask/stream.")

if st.button("Ask", type="primary", disabled=not question.strip(), help="Calls the LLM once"):
    body = {"question": question, "top_k": top_k}
    start = time.perf_counter()
    times = {}
    try:
        if streaming:
            sources_box, answer_box = st.empty(), st.empty()
            text, log, result = "", [], None
            with httpx2.stream("POST", f"{API_URL}/ask/stream", json=body, headers=HEADERS, timeout=200) as response:
                if response.status_code != 200:
                    response.read()
                    st.error(f"{response.status_code}: {response.json()['detail']}")
                    st.stop()
                for event, data in read_events(response):
                    now = time.perf_counter() - start
                    times.setdefault(event, now)
                    log.append({"Seconds": round(now, 2), "Event": event, "Data": json.dumps(data)[:120]})
                    if event == "sources":
                        with sources_box.container():
                            show_sources(data["sources"])
                    elif event == "token":
                        text += data["text"]
                        answer_box.markdown(plain_dollars(text) + " ▌")
                    elif event == "error":
                        st.error(data["detail"])
                    elif event == "done":
                        result = data
                        answer_box.markdown(plain_dollars(data["answer"]))  # the complete, checked text
            if result is None:
                st.stop()
        else:
            with st.spinner("Waiting for the whole answer..."):
                response = httpx2.post(f"{API_URL}/ask", json=body, headers=HEADERS, timeout=200)
            if response.status_code != 200:
                st.error(f"{response.status_code}: {response.json()['detail']}")
                st.stop()
            result, log = response.json(), []
            times["done"] = time.perf_counter() - start
            show_sources(result["sources"])
            st.markdown(plain_dollars(result["answer"]))
    except httpx2.TransportError as error:
        st.error(f"The connection to the API was lost: {error}")
        st.stop()

    columns = st.columns(3)
    for column, label, key in zip(columns, ["Sources shown", "First words", "Finished"], ["sources", "token", "done"]):
        column.metric(label, f"{times.get(key, times['done']):.2f} s")
    st.caption(f"Model: {result['model'] or 'none needed'} · {result['output_tokens']} output tokens · "
               f"cites {result['citations'] or 'nothing'} · search {result['search_ms']} ms")
    if log:
        with st.expander(f"The {len(log)} events, as they arrived"):
            st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch")
