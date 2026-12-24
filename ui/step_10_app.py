import json
import os

import httpx2
import pandas as pd
import streamlit as st

from api.client import demo_users

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8010")

st.title("10 · The full app")
st.caption("Log in, add your own documents, decide who may see them, and chat. Everyone only searches what they may see.")

with st.expander("How it works"):
    st.markdown(
        """
- **Login.** Your password is checked against a slow, salted hash. You get a random token, and every later
  request carries it. The server stores only a hash of the token.
- **Permissions.** Each document is **private** (only its owner), for a **team**, or for **everyone**. The rule is
  part of the search query itself, so a chunk you may not see never leaves the database and never reaches the LLM.
- **Uploads.** `.md` and `.txt` files up to 1 MB. They are private unless you choose otherwise, and you can only
  change or delete your own.
- **Conversations** belong to the user who started them.

Try: log in as **ali** and ask *What is the salary band for a senior engineer?* Then log in as **sara** (HR) and
ask the same question.
"""
    )


def plain_dollars(text: str) -> str:
    return text.replace("$", "\\$")  # Streamlit would read $...$ as a formula


def read_events(response):
    """Yield (event, data) as each Server-Sent Event arrives."""
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            yield event, json.loads(line[6:])


def log_out() -> None:
    for key in ("app_token", "app_user", "app_chat_id", "app_chat"):
        st.session_state.pop(key, None)


def call(method: str, path: str, **kwargs) -> httpx2.Response:
    """A request with the login token. An expired login sends the user back to the form."""
    headers = {"Authorization": f"Bearer {st.session_state.app_token}"}
    response = httpx2.request(method, f"{API_URL}{path}", headers=headers, timeout=kwargs.pop("timeout", 30), **kwargs)
    if response.status_code == 401:
        log_out()
        st.rerun()
    return response


def log_in(username: str, password: str) -> None:
    response = httpx2.post(f"{API_URL}/login", json={"username": username, "password": password}, timeout=30)
    if response.status_code == 200:
        st.session_state.app_token = response.json()["token"]
        st.session_state.app_user = {"username": response.json()["username"], "teams": response.json()["teams"]}
        st.rerun()
    st.error("Wrong username or password." if response.status_code == 401 else f"Login failed ({response.status_code}).")


def show_sources(searched: str | None, sources: list[dict]) -> None:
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

# --- Log in ------------------------------------------------------------------------------
if "app_token" not in st.session_state:
    with st.form("login"):
        username = st.text_input("Username", max_chars=100)
        password = st.text_input("Password", type="password", max_chars=200)
        if st.form_submit_button("Log in", type="primary") and username and password:
            log_in(username, password)
    demo = demo_users()
    if demo:
        st.caption("Demo accounts (created by `python -m rag.seed`; their passwords are in `data/demo_users.json`):")
        for column, account in zip(st.columns(len(demo)), demo):
            if column.button(f"Log in as {account['username']} ({account['role']})", width="stretch"):
                log_in(account["username"], account["password"])
    st.stop()

user = st.session_state.app_user
left, right = st.columns([5, 1], vertical_alignment="center")
left.markdown(f"Logged in as **{user['username']}** · teams: {', '.join(user['teams']) or 'none'}")
if right.button("Log out", width="stretch"):
    call("POST", "/logout")
    log_out()
    st.rerun()

view = st.segmented_control("View", ["Chat", "Documents"], default="Chat", label_visibility="collapsed") or "Chat"

# --- Documents ------------------------------------------------------------------------------
if view == "Documents":
    if note := st.session_state.pop("app_note", None):
        st.success(note)
    documents = call("GET", "/documents").json()
    st.subheader("What you can search")
    st.dataframe(
        pd.DataFrame([{"Document": d["document"], "Chunks": d["chunks"], "Visible to": d["team"] if d["visibility"] == "team" else d["visibility"],
                       "Owner": d["owner"] or "(built in)", "Yours": d["mine"]} for d in documents]),
        hide_index=True, width="stretch",
    )

    choices = ["private"] + [f"team: {team}" for team in user["teams"]] + ["everyone"]

    def as_form(choice: str) -> dict:
        return {"visibility": "team", "team": choice[6:]} if choice.startswith("team: ") else {"visibility": choice}

    st.subheader("Add a document")
    upload = st.file_uploader("A markdown or text file, up to 1 MB", type=["md", "txt"])
    visible_to = st.radio("Who may see it", choices, horizontal=True)
    if st.button("Upload", type="primary", disabled=upload is None):
        with st.spinner("Chunking, embedding and storing..."):
            response = call("POST", "/documents", files={"file": (upload.name, upload.getvalue())},
                            data=as_form(visible_to), timeout=120)
        if response.status_code == 201:
            body = response.json()
            st.session_state.app_note = (f"{body['document']}: {body['status']}, {body['chunks']} chunks in "
                                         f"{body['ingest_ms']} ms, visible to {visible_to}.")
            st.rerun()
        st.error(f"{response.status_code}: {response.json()['detail']}")

    mine = [d for d in documents if d["mine"]]
    if mine:
        st.subheader("Your documents")
        c1, c2, c3, c4 = st.columns([3, 2, 1, 1], vertical_alignment="bottom")
        chosen = c1.selectbox("Document", mine, format_func=lambda d: d["document"])
        current = f"team: {chosen['team']}" if chosen["visibility"] == "team" else chosen["visibility"]
        new = c2.selectbox("Visible to", choices, index=choices.index(current) if current in choices else 0)
        if c3.button("Change", width="stretch", disabled=new == current):
            call("PATCH", f"/documents/{chosen['id']}", json=as_form(new))
            st.session_state.app_note = f"{chosen['document']} is now visible to {new}."
            st.rerun()
        if c4.button("Delete", width="stretch"):
            call("DELETE", f"/documents/{chosen['id']}")
            st.session_state.app_note = f"{chosen['document']} was deleted."
            st.rerun()
    st.stop()

# --- Chat --------------------------------------------------------------------------------------
if "app_chat_id" not in st.session_state:
    st.session_state.app_chat_id = call("POST", "/conversations").json()["conversation_id"]
    st.session_state.app_chat = []  # what this page shows: {question, answer, searched, sources}

if st.button("New conversation", disabled=not st.session_state.app_chat):
    call("DELETE", f"/conversations/{st.session_state.app_chat_id}")
    del st.session_state.app_chat_id
    st.rerun()

for turn in st.session_state.app_chat:
    st.chat_message("user").markdown(plain_dollars(turn["question"]))
    with st.chat_message("assistant"):
        st.markdown(plain_dollars(turn["answer"]))
        show_sources(turn["searched"], turn["sources"])

if question := st.chat_input("Ask about the documents you can see", max_chars=1000):
    st.chat_message("user").markdown(plain_dollars(question))
    with st.chat_message("assistant"):
        status, answer_box = st.empty(), st.empty()
        status.caption("Understanding the question..." if st.session_state.app_chat else "Searching...")
        text, searched, result = "", None, None
        body = {"question": question, "conversation_id": st.session_state.app_chat_id}
        headers = {"Authorization": f"Bearer {st.session_state.app_token}"}
        try:
            with httpx2.stream("POST", f"{API_URL}/ask/stream", json=body, headers=headers, timeout=200) as response:
                if response.status_code == 401:
                    log_out()
                    st.rerun()
                if response.status_code != 200:
                    response.read()
                    st.error(f"{response.status_code}: {response.json()['detail']}")
                    st.stop()
                for event, data in read_events(response):
                    if event == "rewritten":
                        searched = data["question"]
                        status.caption(f"Searching for: *{plain_dollars(searched)}*")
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
            shown = searched if searched and searched != question else None  # only when the rewrite changed something
            show_sources(shown, result["sources"])
            st.session_state.app_chat.append({"question": question, "answer": result["answer"],
                                              "searched": shown, "sources": result["sources"]})
            st.caption(f"rewrite {result['rewrite_ms']} ms · search {result['search_ms']} ms · total {result['total_ms']} ms")
