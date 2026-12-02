-- Step 04: where documents, chunks and their vectors live.
-- Safe to run again and again: everything is IF NOT EXISTS.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              bigserial PRIMARY KEY,
    source          text NOT NULL UNIQUE,       -- "handbook.md": one row per document
    content_hash    text NOT NULL,              -- sha256 of text + chunk settings + model: skip if unchanged
    embedding_model text NOT NULL,              -- vectors from different models don't mix
    chunk_count     int  NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index int    NOT NULL,
    section     text   NOT NULL,
    text        text   NOT NULL,                -- what the LLM sees
    embedding   vector(384) NOT NULL,           -- of "section\ntext" (contextual header)
    UNIQUE (document_id, chunk_index)
);

-- Approximate nearest-neighbour index. vector_cosine_ops: used by the <=> operator only.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
