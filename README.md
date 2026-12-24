# Chat with Documents

A production-grade app for chatting with company documents using Retrieval-Augmented Generation (RAG): ask questions in plain language and get answers grounded in your documents, with citations to the source passages.

The system is built incrementally. Each milestone adds one capability with runnable code, an interactive page in the UI, and a `NOTES.md` explaining the design decisions and trade-offs behind it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # pick the LLM backend (from step 02) and the database URL (from step 04)
```

From step 04 on, the app needs PostgreSQL with the pgvector extension. On macOS, [Postgres.app](https://postgresapp.com) includes both: start it and put its port in `DATABASE_URL`. The app creates the database and tables on first use.

## Run the app

```bash
streamlit run app.py
```

Opens in the browser at http://localhost:8501. Each build step has its own page in the sidebar.

## Run the API

```bash
uvicorn api.main:app --port 8010
```

Interactive docs at http://127.0.0.1:8010/docs. Every endpoint except `/health` and `/login` needs a login token (step 10). Create the demo users once with `python -m rag.seed`; their passwords are in `data/demo_users.json`. There is no HTTPS, so keep the API on this machine.

## Run the tests

```bash
python -m pytest
```

## Roadmap

- [x] **01 — Embeddings and similarity search**
- [x] **02 — Retrieval-augmented answers** with an LLM
- [x] **03 — Document chunking** strategies
- [x] **04 — Vector storage** with Postgres + pgvector
- [x] **05 — Evaluation** with a golden question set
- [x] **06 — Hybrid search** (dense + BM25, merged by Reciprocal Rank Fusion or weighted scores)
- [x] **07 — Reranking** with a local cross-encoder
- [x] **08 — API with streaming responses** (FastAPI, Server-Sent Events)
- [x] **09 — Conversation history and follow-up questions** (query rewriting)
- [x] **10 — Permissions, document uploads and the full app** (login, per-user search, uploads)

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
