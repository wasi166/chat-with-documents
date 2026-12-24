-- Step 04: where documents, chunks and their vectors live.
-- Safe to run again and again: everything is IF NOT EXISTS.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              bigserial PRIMARY KEY,
    source          text NOT NULL,              -- "handbook.md" (unique per owner, see Step 10)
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

-- Step 06: keyword search. Postgres keeps the words of every chunk (stemmed, stopwords
-- removed) in a tsvector that updates itself; the GIN index maps word -> chunks.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', section || ' ' || text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Step 09: conversations. One row in `messages` per exchange (question + answer).
CREATE TABLE IF NOT EXISTS conversations (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),   -- random: can't be guessed
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id              bigserial PRIMARY KEY,                    -- also the order of the turns
    conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question        text NOT NULL,                            -- what the user typed
    standalone      text NOT NULL,                            -- what was searched (the rewrite)
    answer          text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS messages_conversation ON messages (conversation_id, id);

-- Step 10: who is asking, and what they may see.
CREATE TABLE IF NOT EXISTS users (
    id            bigserial PRIMARY KEY,
    username      text NOT NULL UNIQUE,
    password_hash text NOT NULL,                              -- scrypt, never the password itself
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS teams (
    id   bigserial PRIMARY KEY,
    name text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS memberships (
    user_id bigint NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    team_id bigint NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, team_id)
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash text PRIMARY KEY,                              -- sha256 of the token: a stolen table logs nobody in
    user_id    bigint NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);

-- A document has an owner and a visibility. Rows from before Step 10 have no owner and
-- are visible to everyone.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS owner_id bigint REFERENCES users(id) ON DELETE CASCADE;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS team_id bigint REFERENCES teams(id);
ALTER TABLE documents ADD COLUMN IF NOT EXISTS visibility text NOT NULL DEFAULT 'everyone'
    CHECK (visibility IN ('private', 'team', 'everyone'));

-- A name is now unique per owner, not in the whole database: otherwise anyone could
-- replace someone else's "salaries.md" by uploading a file with the same name.
ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_source_key;
CREATE UNIQUE INDEX IF NOT EXISTS documents_owner_source ON documents (COALESCE(owner_id, 0), source);

ALTER TABLE conversations ADD COLUMN IF NOT EXISTS user_id bigint REFERENCES users(id) ON DELETE CASCADE;
