# Chat with Documents

A production-grade app for chatting with company documents using Retrieval-Augmented Generation (RAG): ask questions in plain language and get answers grounded in your documents, with citations to the source passages.

The system is built incrementally. Each milestone adds one capability with runnable code and a `NOTES.md` explaining the design decisions and trade-offs behind it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Roadmap

- [x] **01 — Embeddings and similarity search**
- [ ] **02 — Retrieval-augmented answers** with an LLM
- [ ] **03 — Document chunking** strategies
- [ ] **04 — Vector storage** with Postgres + pgvector
- [ ] **05 — Evaluation** with a golden question set
- [ ] **06 — Hybrid search** (dense + BM25 with Reciprocal Rank Fusion)
- [ ] **07 — Reranking**
- [ ] **08 — API with streaming responses**
- [ ] **09 — Conversation history and follow-up questions**
- [ ] **10 — Permissions, document uploads and the full app**

## Structure

```
steps/
  01_embeddings/
    embeddings.py   # runnable code
    NOTES.md        # design notes and findings
```
