"""Vector storage in Postgres + pgvector (Step 04), plus keyword search (Step 06)
and permissions (Step 10).

Indexing pipeline:  ingest()  chunk -> embed (once) -> store (Postgres fills in the words)
Query pipeline:     search()  embed the question only -> one SQL query per search method

Permissions: pass `user` (rag.auth.User) and every query only looks at documents that
user may see. Without a user nothing is filtered: that is for the step scripts and the
step pages, which run on your own machine. The API always passes one.
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag.chunking import Chunk, Source, chunk_document
from rag.embeddings import DEFAULT_MODEL, embed
from rag.hybrid import combine
from rag.rerank import CANDIDATES
from rag.rerank import rerank as rerank_sources

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/chat_with_documents")
SCHEMA = Path(__file__).with_name("schema.sql")

# Step 03's winner: sentences packed up to 300 characters, split by headings first.
CHUNK_OPTIONS = {"strategy": "sentence", "max_chars": 300, "by_headings": True}

SEARCH_SQL = """
SELECT d.source, c.section, c.text, c.chunk_index,
       1 - (c.embedding <=> %(q)s) AS score,         -- cosine distance -> similarity
       c.id
FROM chunks c
JOIN documents d ON d.id = c.document_id
{where}ORDER BY {order}
LIMIT %(k)s
"""

NEAREST = "c.embedding <=> %(q)s"  # the shape the HNSW index can serve
# The same order, written so that the index can NOT serve it: Postgres then compares the
# question with every chunk it is allowed to look at. Exact, and fast while those are few.
NEAREST_EXACT = "(c.embedding <=> %(q)s) + 0"

# How the question becomes a tsquery. plainto/websearch_to_tsquery join the words with
# AND (&): every word must be in the chunk. "any" swaps the ANDs for ORs, like BM25.
TSQUERY = {
    "all": "websearch_to_tsquery('english', %(text)s)",
    "any": "replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery",
}

KEYWORD_SQL = """
SELECT d.source, c.section, c.text, c.chunk_index,
       1 - (c.embedding <=> %(q)s) AS score,          -- kept for the threshold
       ts_rank(c.tsv, q.query) AS keyword_score,
       c.id
FROM chunks c
JOIN documents d ON d.id = c.document_id
CROSS JOIN (SELECT {tsquery} AS query) AS q
WHERE c.tsv @@ q.query                                -- the shape the GIN index can serve
  AND (%(sources)s::text[] IS NULL OR d.source = ANY(%(sources)s))
{visible}ORDER BY keyword_score DESC
LIMIT %(k)s
"""

# Step 10: the documents a user may see. It is part of the WHERE clause, so a forbidden
# chunk never leaves the database: "everyone" documents, the user's own, and "team"
# documents of a team the user is in. A private document is visible to its owner only.
VISIBLE = """(d.visibility = 'everyone' OR d.owner_id = %(user_id)s
       OR (d.visibility = 'team' AND d.team_id = ANY(%(team_ids)s)))"""

EMBED_BATCH = 64  # chunks embedded per model call during ingest

# A user who can see at most this many chunks is searched exactly, without the vector
# index. The index picks its nearest chunks *before* the permission filter runs, so for
# someone who may see only a small part of the database most of its picks are thrown away.
EXACT_LIMIT = 10_000


def _viewer(user) -> dict:
    return {"user_id": user.id, "team_ids": list(user.team_ids)} if user is not None else {}


# --- Connecting ----------------------------------------------------------------


def connect() -> psycopg.Connection:
    """A new connection that converts numpy arrays <-> vector columns.
    Use as `with connect() as conn:` - it commits at the end, or rolls back on error."""
    conn = psycopg.connect(DATABASE_URL)
    register_vector(conn)  # needs the vector extension, so init_db() must have run once
    return conn


def init_db() -> None:
    """Create the database if it's missing, then the extension, tables and index."""
    try:
        conn = psycopg.connect(DATABASE_URL)
    except psycopg.OperationalError as error:
        if "does not exist" not in str(error):
            raise  # e.g. the server isn't running: let the caller show that
        _create_database()
        conn = psycopg.connect(DATABASE_URL)
    with conn:
        conn.execute(SCHEMA.read_text())


def _create_database() -> None:
    params = conninfo_to_dict(DATABASE_URL)
    name = params["dbname"]
    # CREATE DATABASE can't run inside a transaction, hence autocommit, and it has to be
    # issued from another database (the built-in "postgres" one).
    admin = make_conninfo(DATABASE_URL, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


# --- Indexing --------------------------------------------------------------------


def fingerprint(markdown: str, chunk_options: dict) -> str:
    """Hash of everything that decides the stored vectors: text, chunk settings and model."""
    parts = [markdown, chunk_options, DEFAULT_MODEL]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def ingest(
    markdown: str,
    source: str,
    *,
    owner_id: int | None = None,
    visibility: str = "everyone",
    team_id: int | None = None,
    **chunk_options,
) -> str:
    """Store a document's chunks and vectors. Returns "added", "updated" or "unchanged".
    Re-ingesting the same text with the same settings costs one query and no embedding.
    Options you don't pass keep their CHUNK_OPTIONS value.

    owner_id, visibility ("private", "team", "everyone") and team_id say who may find it
    (Step 10). The same name under another owner is a different document."""
    if visibility == "team" and team_id is None:
        raise ValueError("a team document needs a team")
    team_id = team_id if visibility == "team" else None
    options = {**CHUNK_OPTIONS, **chunk_options}
    content_hash = fingerprint(markdown, options)
    with connect() as conn:
        row = conn.execute(
            "SELECT content_hash, id FROM documents WHERE source = %s AND owner_id IS NOT DISTINCT FROM %s",
            (source, owner_id),  # IS NOT DISTINCT FROM: like =, but NULL matches NULL
        ).fetchone()
        if row and row[0] == content_hash:
            conn.execute("UPDATE documents SET visibility = %s, team_id = %s WHERE id = %s", (visibility, team_id, row[1]))
            return "unchanged"

        # The slow part happens before any write: if it fails, the database is untouched.
        chunks = chunk_document(markdown, source, **options)
        # In batches, not one call: the model answers one caller at a time, and a single
        # call for a large upload would make every search wait until it is finished.
        texts, batches = [c.embedding_text for c in chunks], []
        for i in range(0, len(texts), EMBED_BATCH):
            batches.append(embed(texts[i : i + EMBED_BATCH]))
            time.sleep(0.001)  # let a waiting search take the model before the next batch
        vectors = np.concatenate(batches)

        # Delete + insert in one transaction: readers see the old version or the new one.
        if row:
            conn.execute("DELETE FROM documents WHERE id = %s", (row[1],))  # cascades to chunks
        doc_id = conn.execute(
            """INSERT INTO documents (source, content_hash, embedding_model, chunk_count, owner_id, visibility, team_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (source, content_hash, DEFAULT_MODEL, len(chunks), owner_id, visibility, team_id),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (document_id, chunk_index, section, text, embedding)
                   VALUES (%s, %s, %s, %s, %s)""",
                [(doc_id, c.index, c.section, c.text, v) for c, v in zip(chunks, vectors)],
            )
    return "updated" if row else "added"


# --- Querying ----------------------------------------------------------------------


def search(
    question: str,
    top_k: int = 3,
    threshold: float = 0.0,
    mode: str = "dense",
    fusion: str = "rrf",
    candidates: int = CANDIDATES,
    rrf_k: int = 60,
    keyword_weight: float | None = None,
    rerank: bool = False,
    user=None,
) -> list[Source]:
    """The top_k chunks for the question, best first, scored by cosine similarity.
    user: only search what this user may see (Step 10). None = everything.

    mode "dense": nearest vectors (Step 04). "keyword": Postgres full-text search.
    "hybrid": the best `candidates` of each, merged in Python by RRF or weighted fusion
    (Step 06). Keyword scores here are ts_rank, not BM25: Postgres has no BM25.
    rerank: a cross-encoder reorders the best `candidates` before the top k is cut (Step 07)."""
    query_vector = embed([question])[0]  # the only embedding at query time
    pool = max(top_k, candidates) if rerank or mode != "dense" else top_k
    with connect() as conn:
        dense = _dense_rows(conn, query_vector, pool, user) if mode != "keyword" else []
        keyword = _keyword_rows(conn, question, query_vector, pool, user=user) if mode != "dense" else []
    found = {r[-1]: r for r in dense + keyword}  # chunk id -> row
    dense_ids = [(r[-1], r[4]) for r in dense]  # (chunk id, cosine)
    keyword_ids = [(r[-1], r[5]) for r in keyword]  # (chunk id, ts_rank)
    order = combine(mode, dense_ids, keyword_ids, fusion, rrf_k, keyword_weight)
    rows = [found[key] for key in order[: pool if rerank else top_k]]
    sources = [
        Source(Chunk(text, source, section, index), float(score))
        for source, section, text, index, score, *_ in rows
    ]
    if rerank:  # outside the `with`: no database connection is held while the model runs
        sources = rerank_sources(question, sources, top_k)
    return [s for s in sources if s.score >= threshold]


def keyword_search(
    question: str, top_k: int = 3, match: str = "any", sources: list[str] | None = None, user=None
) -> list[Source]:
    """Postgres full-text search alone. Source.score here is ts_rank, not a similarity.
    match="all" needs every question word in the chunk; "any" needs one."""
    query_vector = embed([question])[0]
    with connect() as conn:
        rows = _keyword_rows(conn, question, query_vector, top_k, match, sources, user)
    return [Source(Chunk(text, source, section, index), float(rank)) for source, section, text, index, _, rank, _ in rows]


def _dense_rows(conn: psycopg.Connection, query_vector, k: int, user=None) -> list[tuple]:
    # ef_search = candidates HNSW keeps; fewer than k would cut results short.
    # SET can't take a bound parameter; k is an int we control.
    conn.execute(f"SET hnsw.ef_search = {max(40, int(k))}")
    if user is None:
        return conn.execute(SEARCH_SQL.format(where="", order=NEAREST), {"q": query_vector, "k": k}).fetchall()

    where, params = f"WHERE {VISIBLE}\n", {"q": query_vector, "k": k, **_viewer(user)}
    visible = conn.execute(f"SELECT COALESCE(sum(d.chunk_count), 0) FROM documents d WHERE {VISIBLE}", params).fetchone()[0]
    if visible > EXACT_LIMIT:
        rows = conn.execute(SEARCH_SQL.format(where=where, order=NEAREST), params).fetchall()
        if len(rows) >= min(k, visible):
            return rows
        # The index came back short: too many of its picks were other people's chunks.
    return conn.execute(SEARCH_SQL.format(where=where, order=NEAREST_EXACT), params).fetchall()


def _keyword_rows(conn, question, query_vector, k, match="any", sources=None, user=None) -> list[tuple]:
    # The format() values are our own constants, never user text.
    query = KEYWORD_SQL.format(tsquery=TSQUERY[match], visible=f"  AND {VISIBLE}\n" if user is not None else "")
    params = {"text": question, "q": query_vector, "k": k, "sources": sources, **_viewer(user)}
    return conn.execute(query, params).fetchall()


def to_tsquery(question: str, match: str = "any") -> str:
    """The tsquery Postgres builds from a question (to see what it searches for)."""
    with connect() as conn:
        return conn.execute(f"SELECT ({TSQUERY[match]})::text", {"text": question}).fetchone()[0]


def explain_search(question: str, top_k: int = 3) -> str:
    """Postgres's plan for the search query: shows whether the HNSW index is used."""
    query_vector = embed([question])[0]
    with connect() as conn:
        rows = conn.execute("EXPLAIN " + SEARCH_SQL.format(where="", order=NEAREST), {"q": query_vector, "k": top_k}).fetchall()
    plan = "\n".join(r[0] for r in rows)
    return re.sub(r"'\[[^\]]*\]'::vector", "'[...384 numbers...]'::vector", plan)  # shorten the vector


# --- Managing documents ---------------------------------------------------------


@dataclass
class DocumentInfo:
    source: str
    chunk_count: int
    embedding_model: str
    ingested_at: datetime
    id: int = 0
    visibility: str = "everyone"
    owner: str | None = None  # username; None for documents from before Step 10
    team: str | None = None
    mine: bool = False


def list_documents(user=None) -> list[DocumentInfo]:
    """The documents `user` may see (None = all of them)."""
    where = f"WHERE {VISIBLE}" if user is not None else ""
    with connect() as conn:
        rows = conn.execute(
            f"""SELECT d.source, d.chunk_count, d.embedding_model, d.ingested_at, d.id, d.visibility,
                       u.username, t.name, COALESCE(d.owner_id = %(me)s::bigint, false)
                FROM documents d
                LEFT JOIN users u ON u.id = d.owner_id
                LEFT JOIN teams t ON t.id = d.team_id
                {where}
                ORDER BY d.source, d.id""",
            {"me": user.id if user is not None else None, **_viewer(user)},
        ).fetchall()
    return [DocumentInfo(*row) for row in rows]


def delete_document(source: str, owner_id: int | None = None) -> bool:
    """Delete a document and (by cascade) its chunks. True if it existed.
    Without an owner this means a document from before Step 10 (one with no owner)."""
    with connect() as conn:
        return conn.execute(
            "DELETE FROM documents WHERE source = %s AND owner_id IS NOT DISTINCT FROM %s", (source, owner_id)
        ).rowcount > 0


def delete_owned(document_id: int, user) -> bool:
    """Delete a document if `user` owns it. False if it doesn't exist *or* isn't theirs:
    the caller can't tell which, so it can't be used to find out what exists."""
    with connect() as conn:
        return conn.execute(
            "DELETE FROM documents WHERE id = %s AND owner_id = %s", (document_id, user.id)
        ).rowcount > 0


def set_visibility(document_id: int, user, visibility: str, team_id: int | None = None) -> bool:
    """Change who may see a document `user` owns. False if it isn't theirs. Takes effect
    on the very next search: there is nothing to re-index."""
    if visibility == "team" and team_id is None:
        raise ValueError("a team document needs a team")
    with connect() as conn:
        return conn.execute(
            "UPDATE documents SET visibility = %s, team_id = %s WHERE id = %s AND owner_id = %s",
            (visibility, team_id if visibility == "team" else None, document_id, user.id),
        ).rowcount > 0
