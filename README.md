# Chat with Documents

Ask questions in plain language and get answers grounded in your own documents, with citations to the source passages. Each user only gets answers from the documents they are allowed to see.

It is a Retrieval-Augmented Generation (RAG) app, built in ten steps. Each step adds one capability, with a standalone script, an interactive page in the UI, and a `NOTES.md` with the design decisions and measured results.

**What it does**

- Log in, upload markdown or text files, and choose who may see each one: only you, a team, or everyone.
- Ask a question and watch the answer stream in, with numbered citations.
- Ask follow-ups such as "and how much notice for it?".
- Says "I don't know" when the documents don't hold the answer.

**Built with:** Python, FastAPI, Streamlit, PostgreSQL + pgvector, sentence-transformers (local embedding and reranking models) and Claude.

## Contents

- [Run it](#run-it)
- [How it works](#how-it-works)
- [The flows](#the-flows): [login](#1-login-a-password-becomes-a-token) · [upload](#2-upload-a-file-becomes-searchable-chunks) · [ask](#3-ask-a-question-becomes-a-streamed-cited-answer) · [search](#4-search-what-one-user-is-allowed-to-find)
- [The data](#the-data)
- [The ten steps and what each one measured](#the-ten-steps-and-what-each-one-measured)
- [Limits](#limits)
- [Structure](#structure)

## Run it

### What you need

- Python 3.10 or newer (built and tested on 3.13).
- PostgreSQL 16 with the pgvector extension. On macOS, [Postgres.app](https://postgresapp.com) includes both.
- One of: the [Claude Code](https://claude.com/claude-code) CLI (uses your Claude subscription), or an Anthropic API key.

### 1. Install

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Then open `.env` and set:

| Setting | Value |
|---|---|
| `LLM_BACKEND` | `claude-code` (the CLI) or `api` (needs `ANTHROPIC_API_KEY`) |
| `DATABASE_URL` | where Postgres listens, for example `postgresql://localhost:5432/chat_with_documents` |

The first run downloads two small models (about 180 MB together). After that, only the LLM call leaves your machine.

### 2. Start Postgres and create the demo data

Start Postgres, then:

```bash
python -m rag.seed
```

This creates the database and tables if they are missing, ingests the two public sample documents (`handbook.md` and `it_error_codes.md`), and adds three demo users with their own documents. It is safe to run again.

| User | Team | Can search |
|---|---|---|
| `sara` | hr | the public documents and `salaries.md` |
| `ali` | engineering | the public documents and his private `ali_notes.md` |
| `omar` | it | the public documents and `it_admin_runbook.md` |

The demo passwords are in `data/demo_users.json`. They are for local use only.

### 3. Start the API

```bash
uvicorn api.main:app --port 8010
```

It loads both models first, which takes about 10 seconds. Interactive API docs are at http://127.0.0.1:8010/docs.

### 4. Start the UI

In a second terminal:

```bash
streamlit run app.py
```

It opens at http://localhost:8501. Page **10 · The full app** is the finished product: log in with one of the demo buttons, chat, and manage documents. Pages 01–09 each demonstrate one build step.

**Try this:** log in as `ali` and ask *"What is the salary band for a senior engineer?"*. He gets "I don't know". Log in as `sara` and ask the same question. She gets the answer with a citation.

### 5. Run the tests

```bash
python -m pytest
```

87 tests. The LLM is always a fake, so they are free. The permission tests use a real Postgres database of their own (`chat_with_documents_test`) and are skipped when Postgres isn't running.

### Use the API directly

Every endpoint except `/health` and `/login` needs the token from `/login`, sent as `Authorization: Bearer <token>`.

| Method and path | What it does |
|---|---|
| `POST /login`, `POST /logout`, `GET /me` | get a token, end the session, who am I |
| `POST /ask` | the whole answer at once |
| `POST /ask/stream` | the answer as Server-Sent Events |
| `POST /search` | only the passages, no LLM call |
| `GET /documents`, `POST /documents` | list what you can search; upload a file |
| `PATCH /documents/{id}`, `DELETE /documents/{id}` | change who sees your document; delete it |
| `POST /conversations`, `GET` / `DELETE /conversations/{id}` | start, read or delete a conversation |
| `GET /health` | is the server up, and can it reach the database |

## How it works

There are two pipelines. **Indexing** runs once per document: split it into chunks, turn each chunk into a vector, store both. **Querying** runs for every question: find the best chunks the user may see, then let the LLM write an answer from them.

```mermaid
flowchart TB
    subgraph entry["Entry points"]
        ui["Streamlit UI :8501<br/>app.py, ui/step_10_app.py"]
        scripts["Step scripts and seed<br/>steps/NN_name/*.py, rag/seed.py"]
    end
    subgraph http["HTTP API"]
        api["FastAPI app :8010<br/>api/main.py"]
    end
    subgraph modules["Modules"]
        auth["Auth<br/>rag/auth.py"]
        answer["Answering<br/>rag/answer.py, rag/conversation.py"]
        store["Store and search<br/>rag/store.py, rag/chunking.py"]
        llm["LLM gateway<br/>rag/llm.py"]
    end
    subgraph storage["Storage and models"]
        pg[("Postgres + pgvector<br/>rag/schema.sql")]
        models["Local models<br/>rag/embeddings.py, rag/rerank.py"]
        claude["Claude<br/>CLI or API"]
    end
    ui -- "HTTP + Bearer token" --> api
    ui -. "pages 01-07 import rag" .-> store
    scripts -. "import rag, no user" .-> store
    api -- "login, user_for_token" --> auth
    api -- "rewrite, answer" --> answer
    api -- "search, ingest" --> store
    answer -- "generate, stream" --> llm
    auth -- "users, sessions" --> pg
    answer -- "turns" --> pg
    store -- "SQL" --> pg
    store -- "embed, rerank" --> models
    llm -- "prompt" --> claude
```

Three boundaries are worth knowing:

- **The full app page talks only to the HTTP API.** It never imports the `rag` package.
- **Every database connection is opened in one place**, `rag/store.py: connect()`.
- **Only `rag/llm.py` talks to Claude**, so the provider can be swapped in one file.

The dashed arrows are the step pages 01–07 and the step scripts. They use the `rag` package directly, without a user, and so see every document. Only the API enforces permissions.

An interactive version of all the diagrams on this page, with the file and function for every block, is in [docs/project-flows.html](docs/project-flows.html). Download it and open it in a browser.

## The flows

Each flow is one path through the code, from the trigger to where the result lands.

### 1. Login: a password becomes a token

```mermaid
flowchart LR
    A["1 Login form<br/>ui/step_10_app.py: log_in()"] --> B["2 POST /login<br/>api/main.py: login()"]
    B --> C["3 Check the password<br/>rag/auth.py: verify_password()"]
    C --> D[("4 Store the session<br/>sessions table")]
    D --> E["5 Keep the token<br/>ui/step_10_app.py: call()"]
    E --> F["6 Every later request<br/>api/main.py: current_user()"]
```

- The password is checked against a salted **scrypt** hash, which is slow on purpose (about 0.4 s), so stolen hashes are expensive to guess.
- The token is 256 random bits. The database stores only its SHA-256 hash, valid for 8 hours.
- A wrong username and a wrong password take the same time and get the same 401, so the reply doesn't reveal which usernames exist.
- From then on, every endpoint asks for the user through `current_user()`. Without a valid token it answers 401.

### 2. Upload: a file becomes searchable chunks

```mermaid
flowchart LR
    A["1 Choose a file<br/>ui/step_10_app.py"] --> B["2 POST /documents<br/>api/main.py: upload_document()"]
    B --> C["3 Fingerprint<br/>rag/store.py: ingest()"]
    C --> D["4 Split into chunks<br/>rag/chunking.py: chunk_document()"]
    D --> E["5 Embed in batches<br/>rag/embeddings.py: embed()"]
    E --> F[("6 Store<br/>documents, chunks")]
```

- **Checks come before the slow part:** file type (`.md`, `.txt`), team membership, size (1 MB) and UTF-8. The file name is cleaned.
- **Fingerprint:** a hash of the text, the chunk settings and the model. An unchanged file stops here and costs one query.
- **Chunks:** split by heading, then into sentences packed up to 300 characters. Each chunk is embedded together with its section path.
- **Embedding** runs in batches of 64, so other users' searches are not blocked during a large upload.
- **Store:** one transaction, with the owner and the visibility. A file is **private** unless the user chooses a team or everyone.

### 3. Ask: a question becomes a streamed, cited answer

```mermaid
flowchart LR
    A["1 Chat input<br/>ui/step_10_app.py"] --> B["2 POST /ask/stream<br/>api/main.py: ask_stream()"]
    B --> C["3 Rewrite a follow-up<br/>rag/conversation.py: rewrite_question()"]
    C --> D["4 Search<br/>rag/store.py: search()"]
    D --> E["5 Build the prompt<br/>rag/answer.py: build_prompt()"]
    E --> F["6 Stream from Claude<br/>rag/llm.py: stream()"]
    F --> G[("7 Save the turn<br/>rag/conversation.py: add_turn()")]
    G --> H["8 Answer and sources<br/>api/main.py: response_out()"]
```

The answer arrives as Server-Sent Events, in this order:

| Event | When | Holds |
|---|---|---|
| `rewritten` | only for a follow-up | the standalone question that will be searched |
| `sources` | after the search | the numbered passages |
| `token` | many times | the next piece of the answer |
| `done` | at the end | the complete answer, with citations checked against the sources |
| `error` | instead of `done` | what went wrong, since the 200 status is already sent |

- **Step 3** runs only when the conversation has history. "How much notice for it?" becomes "How much notice do I have to give for parental leave?", using the last 3 exchanges. A first question skips the call.
- **Step 4** is the search flow below.
- **Step 5:** the passages go inside tags, with `<` and `>` escaped, and the system prompt says they are data. The model must answer only from them, cite them, or say it doesn't know.
- If the search finds nothing above the threshold, the LLM is **not called** and the answer is "I don't know based on the provided documents."
- If the user closes the page, the LLM call is stopped.

### 4. Search: what one user is allowed to find

```mermaid
flowchart LR
    A["1 Embed the question<br/>rag/embeddings.py: embed()"] --> B[("2a Nearest vectors<br/>rag/store.py: _dense_rows()")]
    A --> C[("2b Keyword matches<br/>rag/store.py: _keyword_rows()")]
    B --> D["3 Merge the two lists<br/>rag/hybrid.py: combine()"]
    C --> D
    D --> E["4 Rerank<br/>rag/rerank.py: rerank()"]
    E --> F["5 Threshold<br/>rag/store.py: search()"]
```

- **2a and 2b** are two SQL queries. One finds chunks with a similar meaning (vectors), the other finds chunks with the same words (full text), which is what catches exact codes like `ERR-6104`.
- **The permission rule is part of both queries:**

  ```sql
  WHERE d.visibility = 'everyone'
     OR d.owner_id = :me
     OR (d.visibility = 'team' AND d.team_id = ANY(:my_teams))
  ```

  A chunk the user may not see never leaves the database, so it can't reach the reranker or the LLM.
- **Step 3** merges the two lists by weighted score and keeps 20 candidates.
- **Step 4:** a cross-encoder reads the question and each candidate together, reorders them and keeps the best 3.
- **Step 5** drops anything with a cosine similarity under 0.25.

## The data

Everything is in one Postgres database. The schema is one file, [rag/schema.sql](rag/schema.sql), which runs at startup.

```mermaid
erDiagram
    users ||--o{ documents : "owns (cascade)"
    teams ||--o{ documents : "shared with"
    documents ||--o{ chunks : "has (cascade)"
    users ||--o{ memberships : "cascade"
    teams ||--o{ memberships : "cascade"
    users ||--o{ sessions : "cascade"
    users ||--o{ conversations : "cascade"
    conversations ||--o{ messages : "cascade"

    users {
        bigserial id
        text username
        text password_hash
    }
    teams {
        bigserial id
        text name
    }
    memberships {
        bigint user_id
        bigint team_id
    }
    sessions {
        text token_hash
        bigint user_id
        timestamptz expires_at
    }
    documents {
        bigserial id
        text source
        text content_hash
        bigint owner_id
        bigint team_id
        text visibility
        int chunk_count
    }
    chunks {
        bigserial id
        bigint document_id
        int chunk_index
        text section
        text text
        vector embedding
        tsvector tsv
    }
    conversations {
        uuid id
        bigint user_id
    }
    messages {
        bigserial id
        uuid conversation_id
        text question
        text standalone
        text answer
    }
```

- `documents.visibility` is `private`, `team` or `everyone`. A document name is unique per owner.
- `chunks.embedding` has an HNSW index (vector search) and `chunks.tsv` a GIN index (keyword search).
- Each `messages` row is one exchange: the question as typed, the rewrite that was searched (`standalone`), and the answer.
- Deleting a document deletes its chunks. Deleting a user deletes their sessions, memberships, documents and conversations.

## The ten steps and what each one measured

Every step has a folder under `steps/` with a script and a `NOTES.md`. The numbers come from small test sets written for this project, on one machine.

| Step | Adds | Measured |
|---|---|---|
| [01 Embeddings](steps/01_embeddings/NOTES.md) | search by meaning with a local model | – |
| [02 RAG answers](steps/02_rag_answers/NOTES.md) | grounded answers with citations and "I don't know" | – |
| [03 Chunking](steps/03_chunking/NOTES.md) | splitting by heading and sentence | 300-character chunks with section headers did best |
| [04 Vector store](steps/04_vector_store/NOTES.md) | Postgres + pgvector, HNSW index | re-ingesting an unchanged file costs one query |
| [05 Evaluation](steps/05_evaluation/NOTES.md) | a golden question set, retrieval metrics, an LLM judge | evidence in the top 3: 1.00 on the handbook |
| [06 Hybrid search](steps/06_hybrid_search/NOTES.md) | keyword search merged with vector search | evidence in the top 3: 0.88 → 1.00 |
| [07 Reranking](steps/07_reranking/NOTES.md) | a cross-encoder reorders 20 candidates | right chunk first: 0.76 → 0.95 |
| [08 API and streaming](steps/08_api/NOTES.md) | FastAPI, Server-Sent Events | first words after 1.8 s |
| [09 Conversations](steps/09_conversations/NOTES.md) | follow-ups rewritten before search | evidence in the top 3: 0.50 → 1.00, for about 2 s |
| [10 Permissions and uploads](steps/10_permissions/NOTES.md) | logins, per-user search, uploads | 0 leaks over 3 users × 89 questions |

## Limits

This is a learning project, not a hardened service.

- **No HTTPS and no rate limiting.** Keep the API on `127.0.0.1`.
- **Anyone logged in can publish a document to everyone.** A false public document is repeated in answers; a real app needs a publish role.
- **Uploads are embedded inside the request.** A 1 MB file takes about 10 seconds. A real app would use a background job.
- **Text and markdown only.** No PDFs.
- **The step pages 01–07 and the step scripts read the database directly** and see every document. Only the API enforces permissions.
- **The test sets are small** (16 to 89 questions) and were written by the author.
- With `LLM_BACKEND=claude-code`, answers are billed to your own Claude subscription; that backend is for local use.

## Structure

```
app.py                  # UI entry point: sidebar navigation, one page per step
ui/
  home.py               # overview + roadmap
  step_01_embeddings.py # interactive page for step 01
  step_02_rag_answers.py
  step_03_chunking.py
  step_04_vector_store.py
  step_05_evaluation.py
  step_06_hybrid_search.py
  step_07_reranking.py
  step_08_api.py        # talks to the API over HTTP only
  step_09_chat.py       # a chat, also through the API
  step_10_app.py        # the full app: log in, upload, share, chat
api/
  main.py               # FastAPI app: /login, /ask, /ask/stream, /conversations, /search, /documents, /health
  client.py             # log in as a demo user (for the step pages and scripts)
rag/                    # core logic, reused by the UI and the API
  embeddings.py         # embed, search, similarity, token counts
  chunking.py           # splitters (fixed, sentence, recursive, by headings) -> Chunk
  keyword.py            # tokenizer + BM25 keyword search
  hybrid.py             # merge rankings: RRF and weighted score fusion
  conversation.py       # rewrite follow-up questions; store turns in Postgres
  auth.py               # users, password hashes, login sessions
  seed.py               # demo users, teams and restricted documents
  rerank.py             # second stage: cross-encoder reorders the best candidates
  schema.sql            # tables, HNSW index, full-text column + GIN index
  store.py              # ingest, dense/keyword/hybrid search (filtered per user), list, delete
  llm.py                # the only file that calls the LLM (API or Claude Code)
  answer.py             # retrieve -> build prompt -> generate
  evaluation.py         # retrieval metrics, answer checks, LLM judge
steps/
  01_embeddings/
    embeddings.py       # minimal standalone script for the concept
    NOTES.md            # design notes and findings
  02_rag_answers/
  03_chunking/
  04_vector_store/
  05_evaluation/
  06_hybrid_search/
  07_reranking/
  08_api/
  09_conversations/
  10_permissions/
tests/                  # fake LLM; the permission tests use a real test database
docs/
  project-flows.html    # interactive diagrams of the architecture, flows and data
data/
  handbook.md           # sample document used from step 03 on
  it_error_codes.md     # 28 similar error codes, the hard case for embeddings (step 06)
  golden.json           # 46 evaluation questions with evidence (steps 05-06)
  golden_hard.json      # 27 harder ones, where several chunks look right (step 07)
  golden_conversations.json  # 20 follow-up questions with their history (step 09)
  salaries.md, it_admin_runbook.md, ali_notes.md  # restricted documents (step 10)
  golden_permissions.json    # 16 questions about the restricted documents (step 10)
  demo_users.json            # demo accounts for local use
```
