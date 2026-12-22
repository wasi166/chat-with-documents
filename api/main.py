"""The HTTP API (Step 08): the RAG functions, for any app that can send a request.

Run (from the project root):
    uvicorn api.main:app --port 8010      # then open http://127.0.0.1:8010/docs

No login yet (Step 10), so it must only listen on this machine: uvicorn's default, 127.0.0.1.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import anyio
import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag import store
from rag.answer import AnswerStream, RAGAnswer, answer_from, cited_numbers
from rag.chunking import Source
from rag.embeddings import embed
from rag.llm import BACKEND, LLMError
from rag.rerank import rerank_scores

log = logging.getLogger("uvicorn.error")

# What Steps 05-07 measured as best: hybrid search, 20 candidates, rerank, cosine >= 0.25.
SEARCH = {"mode": "hybrid", "fusion": "weighted", "candidates": 20, "rerank": True, "threshold": 0.25}


# --- Startup ------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models before accepting requests, so the first user doesn't wait for them."""
    start = time.perf_counter()
    embed(["warm up"])
    rerank_scores("warm up", ["warm up"])
    try:
        store.init_db()
    except psycopg.OperationalError as error:
        log.warning("Postgres is not reachable yet: %s", error)  # /health reports it
    log.info("Models ready in %.1f s", time.perf_counter() - start)
    yield  # the server runs here; anything after this line would run at shutdown


app = FastAPI(title="Chat with Documents", version="0.8", lifespan=lifespan)
# Refuse requests for any other host name: stops a web page from reaching this local
# server by pointing its own domain at 127.0.0.1 (DNS rebinding).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


# --- What goes in and out ------------------------------------------------------------


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int = Field(3, ge=1, le=10, description="Passages sent to the LLM")


class SourceOut(BaseModel):
    n: int = Field(description="The number the answer cites, as in [1]")
    document: str
    section: str
    text: str
    score: float = Field(description="Cosine similarity")
    rerank_score: float | None


class AskResponse(BaseModel):
    answer: str
    citations: list[int] = Field(description="Cited source numbers that really exist")
    sources: list[SourceOut]
    model: str | None = Field(description="null if no LLM was needed")
    input_tokens: int
    output_tokens: int
    search_ms: int
    total_ms: int


class SearchResponse(BaseModel):
    sources: list[SourceOut]
    search_ms: int


class DocumentOut(BaseModel):
    document: str
    chunks: int
    ingested_at: str


def ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def find(request: AskRequest) -> tuple[list[Source], int]:
    start = time.perf_counter()
    sources = store.search(request.question, request.top_k, **SEARCH)
    return sources, ms_since(start)


def sources_out(sources: list[Source]) -> list[SourceOut]:
    return [
        SourceOut(n=n, document=s.chunk.source, section=s.chunk.section, text=s.chunk.text,
                  score=s.score, rerank_score=s.rerank_score)
        for n, s in enumerate(sources, start=1)
    ]


def response_out(result: RAGAnswer, search_ms: int, total_ms: int) -> AskResponse:
    return AskResponse(
        answer=result.text,
        citations=sorted(n for n in cited_numbers(result.text) if 1 <= n <= len(result.sources)),
        sources=sources_out(result.sources),
        model=result.llm.model if result.llm else None,
        input_tokens=result.llm.input_tokens if result.llm else 0,
        output_tokens=result.llm.output_tokens if result.llm else 0,
        search_ms=search_ms,
        total_ms=total_ms,
    )


# --- Errors: a clear status and message for the client, the details only in the log -------


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, error: Exception) -> JSONResponse:
    log.error("Database error: %s", error)
    return JSONResponse({"detail": "The document database is not available."}, status_code=503)


@app.exception_handler(LLMError)
def llm_down(request: Request, error: Exception) -> JSONResponse:
    log.error("LLM error: %s", error)
    return JSONResponse({"detail": "The language model is not available."}, status_code=503)


# --- Endpoints ---------------------------------------------------------------------------
# Plain `def`, not `async def`: search and the LLM call block, so FastAPI runs each request
# in a worker thread. Inside `async def` they would freeze every other request.


@app.get("/health")
def health() -> JSONResponse:
    """Is the server able to answer? 503 when the database can't be reached."""
    try:
        with store.connect() as conn:
            conn.execute("SELECT 1")
        database = True
    except psycopg.Error:
        database = False
    body = {"status": "ok" if database else "unavailable", "database": database, "llm_backend": BACKEND}
    return JSONResponse(body, status_code=200 if database else 503)


@app.get("/documents")
def documents() -> list[DocumentOut]:
    return [DocumentOut(document=d.source, chunks=d.chunk_count, ingested_at=d.ingested_at.isoformat())
            for d in store.list_documents()]


@app.post("/search")
def search(request: AskRequest) -> SearchResponse:
    """Only the passages an answer would be based on. No LLM call."""
    sources, search_ms = find(request)
    return SearchResponse(sources=sources_out(sources), search_ms=search_ms)


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    """The whole answer at once. "I don't know" is a normal answer (200)."""
    start = time.perf_counter()
    sources, search_ms = find(request)
    result = answer_from(request.question, sources)
    return response_out(result, search_ms, ms_since(start))


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event. json.dumps keeps the data on one line, whatever the text holds."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """The answer as Server-Sent Events: `sources`, then many `token`, then `done`
    (with the complete, checked answer) or `error`."""
    start = time.perf_counter()
    # Before the response starts, so a dead database still gives a real 503.
    sources, search_ms = find(request)

    async def events() -> AsyncIterator[str]:
        yield sse("sources", {"sources": [s.model_dump() for s in sources_out(sources)], "search_ms": search_ms})
        reply = None
        try:
            reply = AnswerStream(request.question, sources)
            pieces = iter(reply)
            while True:
                # Wait for the next piece in a thread. If the client leaves, this await is
                # cancelled at once and the thread is left behind until close() frees it.
                text = await anyio.to_thread.run_sync(next, pieces, None, abandon_on_cancel=True)
                if text is None:
                    break
                yield sse("token", {"text": text})
            yield sse("done", response_out(reply.result, search_ms, ms_since(start)).model_dump())
        except LLMError as error:
            # The 200 status has already been sent, so the failure has to be an event.
            log.error("LLM error while streaming: %s", error)
            yield sse("error", {"detail": "The language model stopped before finishing."})
        finally:  # also runs when the client disconnects
            if reply:
                reply.close()  # stop the LLM: nobody is reading any more

    # no-cache and no buffering: a proxy such as Nginx must pass each event on immediately.
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
