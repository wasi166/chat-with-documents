"""Vector storage in Postgres + pgvector (Step 04).

Indexing pipeline:  ingest()  chunk -> embed (once) -> store
Query pipeline:     search()  embed the question only -> one SQL query
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from rag.chunking import Chunk, Source, chunk_document
from rag.embeddings import DEFAULT_MODEL, embed

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/chat_with_documents")
SCHEMA = Path(__file__).with_name("schema.sql")

# Step 03's winner: sentences packed up to 300 characters, split by headings first.
CHUNK_OPTIONS = {"strategy": "sentence", "max_chars": 300, "by_headings": True}

SEARCH_SQL = """
SELECT d.source, c.section, c.text, c.chunk_index,
       1 - (c.embedding <=> %(q)s) AS score          -- cosine distance -> similarity
FROM chunks c
JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> %(q)s                       -- the shape the HNSW index can serve
LIMIT %(k)s
"""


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


def ingest(markdown: str, source: str, **chunk_options) -> str:
    """Store a document's chunks and vectors. Returns "added", "updated" or "unchanged".
    Re-ingesting the same text with the same settings costs one query and no embedding.
    Options you don't pass keep their CHUNK_OPTIONS value."""
    options = {**CHUNK_OPTIONS, **chunk_options}
    content_hash = fingerprint(markdown, options)
    with connect() as conn:
        row = conn.execute("SELECT content_hash FROM documents WHERE source = %s", (source,)).fetchone()
        if row and row[0] == content_hash:
            return "unchanged"

        # The slow part happens before any write: if it fails, the database is untouched.
        chunks = chunk_document(markdown, source, **options)
        vectors = embed([c.embedding_text for c in chunks])  # one batch

        # Delete + insert in one transaction: readers see the old version or the new one.
        conn.execute("DELETE FROM documents WHERE source = %s", (source,))  # cascades to chunks
        doc_id = conn.execute(
            """INSERT INTO documents (source, content_hash, embedding_model, chunk_count)
               VALUES (%s, %s, %s, %s) RETURNING id""",
            (source, content_hash, DEFAULT_MODEL, len(chunks)),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (document_id, chunk_index, section, text, embedding)
                   VALUES (%s, %s, %s, %s, %s)""",
                [(doc_id, c.index, c.section, c.text, v) for c, v in zip(chunks, vectors)],
            )
    return "updated" if row else "added"


# --- Querying ----------------------------------------------------------------------


def search(question: str, top_k: int = 3, threshold: float = 0.0) -> list[Source]:
    """The top_k chunks closest to the question, best first, scored like Steps 01-03."""
    query_vector = embed([question])[0]  # the only embedding at query time
    with connect() as conn:
        # ef_search = candidates HNSW keeps; fewer than top_k would cut results short.
        # SET can't take a bound parameter; top_k is an int we control.
        conn.execute(f"SET hnsw.ef_search = {max(40, int(top_k))}")
        rows = conn.execute(SEARCH_SQL, {"q": query_vector, "k": top_k}).fetchall()
    return [
        Source(Chunk(text, source, section, index), float(score))
        for source, section, text, index, score in rows
        if score >= threshold
    ]


def explain_search(question: str, top_k: int = 3) -> str:
    """Postgres's plan for the search query: shows whether the HNSW index is used."""
    query_vector = embed([question])[0]
    with connect() as conn:
        rows = conn.execute("EXPLAIN " + SEARCH_SQL, {"q": query_vector, "k": top_k}).fetchall()
    plan = "\n".join(r[0] for r in rows)
    return re.sub(r"'\[[^\]]*\]'::vector", "'[...384 numbers...]'::vector", plan)  # shorten the vector


# --- Managing documents ---------------------------------------------------------


@dataclass
class DocumentInfo:
    source: str
    chunk_count: int
    embedding_model: str
    ingested_at: datetime


def list_documents() -> list[DocumentInfo]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT source, chunk_count, embedding_model, ingested_at FROM documents ORDER BY source"
        ).fetchall()
    return [DocumentInfo(*row) for row in rows]


def delete_document(source: str) -> bool:
    """Delete a document and (by cascade) its chunks. True if it existed."""
    with connect() as conn:
        return conn.execute("DELETE FROM documents WHERE source = %s", (source,)).rowcount > 0
