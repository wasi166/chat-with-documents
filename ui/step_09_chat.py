import json
import os

import httpx2
import pandas as pd
import streamlit as st

from api.client import login

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8010")

st.title("09 · Chat with follow-ups")
st.caption("A conversation through the API. Follow-up questions are rewritten to stand alone before the search.")

with st.expander("How it works"):
    st.markdown(
        """
- Search only sees the newest message, so *"How much notice do I have to give for it?"* would find the wrong passage.
- For every question after the first, a small LLM call first **rewrites** it using the last 3 exchanges:
  *"How much notice do I have to give for paid parental leave?"*. That rewrite is what gets searched.
- The answer is then written from the passages, with the conversation shown to the model only so it understands the question.
- The conversation is stored in Postgres under a random id. **New conversation** deletes it.

Try: *How many weeks of paid parental leave are there?* → *How much notice do I have to give for it?* →
*Can I split it up?* → *What does ERR-6140 mean?*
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


def show_details(searched: str | None, sources: list[dict]) -> None:
    if searched:
        st.caption(f"Searched for: *{plain_dollars(searched)}*")
    if sources:
        with st.expander(f"{len(sources)} sources"):
            st.dataframe(
                pd.DataFrame([{"#": s["n"], "Document": s["document"], "Section": s["section"].split(" > ")[-1],
                               "Text": s["text"]} for s in sources]),
                hide_index=True, width="stretch",
            )


# --- Is the API running? ---------------------------------------------------------------
try:
    health = httpx2.get(f"{API_URL}/health", timeout=5).json()
    if "llm_backend" not in health:
        raise ValueError("another program is using this port")
except (httpx2.TransportError, ValueError):
    st.error(f"The API isn't running at {API_URL}. Start it in a second terminal, from the project folder:")
    st.code(".venv/bin/uvicorn api.main:app --port 8010", language="bash")
    st.stop()
if not health["database"]:
    st.error("The API is running but can't reach Postgres. Start Postgres.app and reload this page.")
    st.stop()

# Since Step 10 the API needs a login: this page uses the demo account "sara".
try:
    if "demo_headers" not in st.session_state or httpx2.get(
            f"{API_URL}/me", headers=st.session_state.demo_headers, timeout=10).status_code != 200:
        st.session_state.demo_headers = login(API_URL)
except RuntimeError as error:
    st.error(str(error))
    st.stop()
HEADERS = st.session_state.demo_headers

# --- The conversation so far -----------------------------------------------------------------
if "chat_id" not in st.session_state:
    st.session_state.chat_id = httpx2.post(f"{API_URL}/conversations", headers=HEADERS, timeout=10).json()["conversation_id"]
    st.session_state.chat = []  # what this page shows: {question, answer, searched, sources}

if st.button("New conversation", disabled=not st.session_state.chat):
    httpx2.delete(f"{API_URL}/conversations/{st.session_state.chat_id}", headers=HEADERS, timeout=10)
    del st.session_state.chat_id
    st.rerun()

for turn in st.session_state.chat:
    st.chat_message("user").markdown(plain_dollars(turn["question"]))
    with st.chat_message("assistant"):
        st.markdown(plain_dollars(turn["answer"]))
        show_details(turn["searched"], turn["sources"])

# --- A new question ------------------------------------------------------------------------------
if question := st.chat_input("Ask about the handbook or an error code", max_chars=1000):
    st.chat_message("user").markdown(plain_dollars(question))
    with st.chat_message("assistant"):
        status, answer_box = st.empty(), st.empty()
        status.caption("Understanding the question..." if st.session_state.chat else "Searching...")
        text, searched, sources, result = "", None, [], None
        body = {"question": question, "conversation_id": st.session_state.chat_id}
        try:
            with httpx2.stream("POST", f"{API_URL}/ask/stream", json=body, headers=HEADERS, timeout=200) as response:
                if response.status_code != 200:
                    response.read()
                    st.error(f"{response.status_code}: {response.json()['detail']}")
                    st.stop()
                for event, data in read_events(response):
                    if event == "rewritten":
                        searched = data["question"]
                        status.caption(f"Searching for: *{plain_dollars(searched)}*")
                    elif event == "sources":
                        sources = data["sources"]
                    elif event == "token":
                        text += data["text"]
                        answer_box.markdown(plain_dollars(text) + " ▌")
                    elif event == "error":
                        st.error(data["detail"])
                    elif event == "done":
                        result = data
        except httpx2.TransportError as error:
            st.error(f"The connection to the API was lost: {error}")
        if result:
            status.empty()
            answer_box.markdown(plain_dollars(result["answer"]))
            # Only show "searched for" when the rewrite changed something.
            shown = searched if searched and searched != question else None
            show_details(shown, result["sources"])
            st.session_state.chat.append({"question": question, "answer": result["answer"],
                                          "searched": shown, "sources": result["sources"]})
            st.caption(f"rewrite {result['rewrite_ms']} ms · search {result['search_ms']} ms · total {result['total_ms']} ms")
