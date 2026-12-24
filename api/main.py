"""The HTTP API (Steps 08-10): the RAG functions, for any app that can send a request.

Run (from the project root):
    python -m rag.seed                    # once: demo users and their documents
    uvicorn api.main:app --port 8010      # then open http://127.0.0.1:8010/docs

Every endpoint except /health and /login needs "Authorization: Bearer <token>" (Step 10).
There is no HTTPS here, so keep it on this machine: uvicorn's default, 127.0.0.1.
"""

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import PurePath
from typing import Annotated, Literal
from uuid import UUID

import anyio
import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag import auth, conversation, store
from rag.answer import AnswerStream, RAGAnswer, answer_from, cited_numbers
from rag.auth import User
from rag.chunking import Source
from rag.conversation import ConversationNotFound, Turn
from rag.embeddings import embed
from rag.llm import BACKEND, LLMError
from rag.rerank import rerank_scores

log = logging.getLogger("uvicorn.error")

# What Steps 05-07 measured as best: hybrid search, 20 candidates, rerank, cosine >= 0.25.
SEARCH = {"mode": "hybrid", "fusion": "weighted", "candidates": 20, "rerank": True, "threshold": 0.25}

# Uploads (Step 10). Checked before any chunking or embedding is done.
MAX_UPLOAD_BYTES = 1_000_000
UPLOAD_TYPES = {".md", ".txt"}
Visibility = Literal["private", "team", "everyone"]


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


app = FastAPI(title="Chat with Documents", version="1.0", lifespan=lifespan)
# Refuse requests for any other host name: stops a web page from reaching this local
# server by pointing its own domain at 127.0.0.1 (DNS rebinding).
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


# --- Who is asking (Step 10) -------------------------------------------------------------

bearer = HTTPBearer(auto_error=False)  # reads the "Authorization: Bearer <token>" header


def current_user(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> User:
    """The logged-in user, or 401. Endpoints ask for it with `user: Me`, and FastAPI runs
    this first: an endpoint that takes a user can't be reached without a valid token."""
    user = auth.user_for_token(credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(401, "Log in first.", headers={"WWW-Authenticate": "Bearer"})
    return user


Me = Annotated[User, Depends(current_user)]


# --- What goes in and out ------------------------------------------------------------


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int = Field(3, ge=1, le=10, description="Passages sent to the LLM")
    conversation_id: UUID | None = Field(None, description="From POST /conversations. Omit for a single question.")


class SourceOut(BaseModel):
    n: int = Field(description="The number the answer cites, as in [1]")
    document: str
    section: str
    text: str
    score: float = Field(description="Cosine similarity")
    rerank_score: float | None


class AskResponse(BaseModel):
    answer: str
    standalone_question: str = Field(description="What was searched: a follow-up is rewritten to stand alone")
    citations: list[int] = Field(description="Cited source numbers that really exist")
    sources: list[SourceOut]
    model: str | None = Field(description="null if no LLM was needed")
    input_tokens: int
    output_tokens: int
    rewrite_ms: int
    search_ms: int
    total_ms: int


class LoginRequest(BaseModel):
    username: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    password: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class LoginResponse(BaseModel):
    token: str = Field(description="Send as 'Authorization: Bearer <token>'")
    username: str
    teams: list[str]
    expires_at: str


class MeResponse(BaseModel):
    username: str
    teams: list[str]


class VisibilityRequest(BaseModel):
    visibility: Visibility
    team: str | None = Field(None, description="Needed for 'team': one of your own teams")


class ConversationOut(BaseModel):
    conversation_id: str
    turns: list[Turn]


class SearchResponse(BaseModel):
    sources: list[SourceOut]
    search_ms: int


class DocumentOut(BaseModel):
    id: int
    document: str
    chunks: int
    ingested_at: str
    visibility: Visibility
    team: str | None
    owner: str | None = Field(description="null for the built-in documents")
    mine: bool = Field(description="Only your own documents can be changed or deleted")
    status: str | None = Field(None, description="After an upload: added, updated or unchanged")
    ingest_ms: int | None = None


def ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def find(question: str, top_k: int, user: User) -> tuple[list[Source], int]:
    """Search only what `user` may see: the permission check is inside the SQL."""
    start = time.perf_counter()
    sources = store.search(question, top_k, **SEARCH, user=user)
    return sources, ms_since(start)


def history_of(request: AskRequest, user: User) -> list[Turn]:
    """The recent turns of the request's conversation ([] for a single question).
    Someone else's conversation raises ConversationNotFound, like one that doesn't exist."""
    if not request.conversation_id:
        return []
    return conversation.get_turns(str(request.conversation_id), user_id=user.id)


def standalone(history: list[Turn], question: str) -> tuple[str, int]:
    """(the question to search, ms spent). Calls the LLM only for a follow-up."""
    start = time.perf_counter()
    return conversation.rewrite_question(history, question).question, ms_since(start)


def remember(request: AskRequest, searched: str, answer: str) -> None:
    if request.conversation_id:
        conversation.add_turn(str(request.conversation_id), request.question, searched, answer)


def sources_out(sources: list[Source]) -> list[SourceOut]:
    return [
        SourceOut(n=n, document=s.chunk.source, section=s.chunk.section, text=s.chunk.text,
                  score=s.score, rerank_score=s.rerank_score)
        for n, s in enumerate(sources, start=1)
    ]


def document_out(d: store.DocumentInfo, **extra) -> DocumentOut:
    return DocumentOut(id=d.id, document=d.source, chunks=d.chunk_count, ingested_at=d.ingested_at.isoformat(),
                       visibility=d.visibility, team=d.team, owner=d.owner, mine=d.mine, **extra)


def team_id_for(user: User, visibility: str, team: str | None) -> int | None:
    """The id of `team` if the document is for a team. You can only share with your own teams."""
    if visibility != "team":
        return None
    team_id = next((i for i, name in user.teams.items() if name == team), None)
    if team_id is None:
        raise HTTPException(422, "Choose one of your own teams.")
    return team_id


def safe_name(filename: str | None) -> str:
    """The upload's name is user input too: keep the last path part and plain characters."""
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", PurePath((filename or "").replace("\\", "/")).name).strip()[:100]
    if not name.strip("._ "):
        raise HTTPException(422, "The file needs a name.")
    return name


def response_out(result: RAGAnswer, searched: str, rewrite_ms: int, search_ms: int, total_ms: int) -> AskResponse:
    return AskResponse(
        answer=result.text,
        standalone_question=searched,
        citations=sorted(n for n in cited_numbers(result.text) if 1 <= n <= len(result.sources)),
        sources=sources_out(result.sources),
        model=result.llm.model if result.llm else None,
        input_tokens=result.llm.input_tokens if result.llm else 0,
        output_tokens=result.llm.output_tokens if result.llm else 0,
        rewrite_ms=rewrite_ms,
        search_ms=search_ms,
        total_ms=total_ms,
    )


# --- Errors: a clear status and message for the client, the details only in the log -------


@app.exception_handler(psycopg.OperationalError)
def database_down(request: Request, error: Exception) -> JSONResponse:
    log.error("Database error: %s", error)
    return JSONResponse({"detail": "The document database is not available."}, status_code=503)


@app.exception_handler(ConversationNotFound)
def no_such_conversation(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": "Conversation not found."}, status_code=404)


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


@app.post("/login")
def login(request: LoginRequest) -> LoginResponse:
    """Swap a username and password for a token. A wrong name and a wrong password get
    the same answer, so the reply doesn't reveal which usernames exist."""
    session = auth.login(request.username, request.password)
    if session is None:
        raise HTTPException(401, "Wrong username or password.")
    token, expires = session
    user = auth.user_for_token(token)
    return LoginResponse(token=token, username=user.username, teams=list(user.teams.values()),
                         expires_at=expires.isoformat())


@app.post("/logout", status_code=204)
def logout(user: Me, credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]) -> None:
    """End the session now: the token stops working at once."""
    auth.logout(credentials.credentials)


@app.get("/me")
def me(user: Me) -> MeResponse:
    return MeResponse(username=user.username, teams=list(user.teams.values()))


@app.get("/documents")
def documents(user: Me) -> list[DocumentOut]:
    """The documents you can search: public ones, your own and your teams'."""
    return [document_out(d) for d in store.list_documents(user)]


@app.post("/documents", status_code=201)
def upload_document(
    user: Me,
    file: UploadFile,
    visibility: Annotated[Visibility, Form()] = "private",
    team: Annotated[str | None, Form()] = None,
) -> DocumentOut:
    """Add a text or markdown file (or replace your own file of the same name). It is
    private unless you say otherwise. Every check comes before the slow part, embedding."""
    name = safe_name(file.filename)
    if PurePath(name).suffix.lower() not in UPLOAD_TYPES:
        raise HTTPException(415, "Only .md and .txt files can be uploaded.")
    team_id = team_id_for(user, visibility, team)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)  # never read more than the limit into memory
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_BYTES // 1000} KB.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, "The file is not UTF-8 text.") from None
    if not text.strip() or "\x00" in text:
        raise HTTPException(422, "The file has no readable text.")

    start = time.perf_counter()
    status = store.ingest(text, name, owner_id=user.id, visibility=visibility, team_id=team_id)
    ingest_ms = ms_since(start)
    stored = next(d for d in store.list_documents(user) if d.mine and d.source == name)
    log.info("%s uploaded %s (%s, %d chunks, %d ms)", user.username, name, visibility, stored.chunk_count, ingest_ms)
    return document_out(stored, status=status, ingest_ms=ingest_ms)


@app.patch("/documents/{document_id}")
def share_document(document_id: int, request: VisibilityRequest, user: Me) -> DocumentOut:
    """Change who can see one of your documents. It applies from the next search on."""
    team_id = team_id_for(user, request.visibility, request.team)
    if not store.set_visibility(document_id, user, request.visibility, team_id):
        raise HTTPException(404, "Document not found.")
    return document_out(next(d for d in store.list_documents(user) if d.id == document_id))


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, user: Me) -> None:
    """Delete one of your documents. Someone else's document answers 404, exactly like
    one that doesn't exist: 403 would confirm that it is there."""
    if not store.delete_owned(document_id, user):
        raise HTTPException(404, "Document not found.")


@app.post("/conversations", status_code=201)
def new_conversation(user: Me) -> ConversationOut:
    """Start a conversation; send its id with each question to allow follow-ups."""
    return ConversationOut(conversation_id=conversation.start_conversation(user.id), turns=[])


@app.get("/conversations/{conversation_id}")
def read_conversation(conversation_id: UUID, user: Me) -> ConversationOut:
    turns = conversation.get_turns(str(conversation_id), None, user_id=user.id)
    return ConversationOut(conversation_id=str(conversation_id), turns=turns)


@app.delete("/conversations/{conversation_id}", status_code=204)
def forget_conversation(conversation_id: UUID, user: Me) -> None:
    if not conversation.delete_conversation(str(conversation_id), user_id=user.id):
        raise ConversationNotFound(conversation_id)


@app.post("/search")
def search(request: AskRequest, user: Me) -> SearchResponse:
    """Only the passages an answer would be based on. No LLM call, so no rewriting either."""
    sources, search_ms = find(request.question, request.top_k, user)
    return SearchResponse(sources=sources_out(sources), search_ms=search_ms)


@app.post("/ask")
def ask(request: AskRequest, user: Me) -> AskResponse:
    """The whole answer at once. "I don't know" is a normal answer (200)."""
    start = time.perf_counter()
    history = history_of(request, user)
    searched, rewrite_ms = standalone(history, request.question)
    sources, search_ms = find(searched, request.top_k, user)
    result = answer_from(request.question, sources, conversation.format_history(history) if history else "")
    remember(request, searched, result.text)
    return response_out(result, searched, rewrite_ms, search_ms, ms_since(start))


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event. json.dumps keeps the data on one line, whatever the text holds."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream")
def ask_stream(request: AskRequest, user: Me) -> StreamingResponse:
    """The answer as Server-Sent Events: (`rewritten`, for a follow-up,) `sources`, many
    `token`, then `done` (with the complete, checked answer) or `error`."""
    start = time.perf_counter()
    # Before the response starts, so a dead database or an unknown conversation still gets
    # a real error status.
    history = history_of(request, user)
    first = None if history else find(request.question, request.top_k, user)

    async def events() -> AsyncIterator[str]:
        reply = None
        try:
            if history:
                # A follow-up: rewriting takes an LLM call, so it happens inside the stream,
                # where the client can already be told what is going on.
                searched, rewrite_ms = await in_thread(standalone, history, request.question)
                yield sse("rewritten", {"question": searched, "rewrite_ms": rewrite_ms})
                sources, search_ms = await in_thread(find, searched, request.top_k, user)
            else:
                searched, rewrite_ms, (sources, search_ms) = request.question, 0, first
            yield sse("sources", {"sources": [s.model_dump() for s in sources_out(sources)], "search_ms": search_ms})

            reply = AnswerStream(request.question, sources, conversation.format_history(history) if history else "")
            pieces = iter(reply)
            while True:
                # Wait for the next piece in a thread. If the client leaves, this await is
                # cancelled at once and the thread is left behind until close() frees it.
                text = await in_thread(next, pieces, None)
                if text is None:
                    break
                yield sse("token", {"text": text})
            await in_thread(remember, request, searched, reply.result.text)
            done = response_out(reply.result, searched, rewrite_ms, search_ms, ms_since(start))
            yield sse("done", done.model_dump())
        except LLMError as error:
            # The 200 status has already been sent, so the failure has to be an event.
            log.error("LLM error while streaming: %s", error)
            yield sse("error", {"detail": "The language model stopped before finishing."})
        except psycopg.OperationalError as error:
            log.error("Database error while streaming: %s", error)
            yield sse("error", {"detail": "The document database is not available."})
        finally:  # also runs when the client disconnects
            if reply:
                reply.close()  # stop the LLM: nobody is reading any more

    # no-cache and no buffering: a proxy such as Nginx must pass each event on immediately.
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def in_thread(function, *args):
    """Run blocking work off the event loop; stop waiting for it if the client leaves."""
    return await anyio.to_thread.run_sync(function, *args, abandon_on_cancel=True)
