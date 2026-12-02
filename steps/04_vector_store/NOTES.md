# Step 04 — Vector storage with Postgres + pgvector

## The idea

Until Step 03, every question re-embedded every chunk and threw the vectors away. That's fine for 26 chunks, but impossible for 200,000. So the work is split into two pipelines:

| Indexing (once per document) | Querying (every question) |
|---|---|
| chunk → embed → **store** | embed the question → **search the store** → LLM |
| slow is fine, runs in the background | must be fast |
| repeated only when a document changes | embeds one short text |

## Why Postgres + pgvector

pgvector adds a `vector` column type and nearest-neighbour search to ordinary Postgres.
- **One database for everything.** Users, permissions and chat history (Steps 09–10) are relational. "Only chunks this user may see" becomes a `JOIN` + `WHERE`, not two systems to keep in sync.
- **Transactions.** Replacing a document's chunks is atomic.
- **Familiar tools** for backups, migrations and SQL. It's fast enough for millions of vectors. Dedicated vector databases (Pinecone, Qdrant, ...) pay off at hundreds of millions, or when vector search is the whole product.

## Storing and comparing vectors

`embedding vector(384)`: the dimension is part of the column type, so vectors from a different-sized model are rejected.

| Operator | Meaning |
|---|---|
| `<=>` | cosine distance = 1 − cosine similarity (we use this) |
| `<->` | Euclidean distance |
| `<#>` | negative inner product (negative because Postgres sorts ascending) |

These are distances (smaller is closer), so queries are `ORDER BY embedding <=> q LIMIT k`, and `1 - distance` turns them back into the scores used since Step 01. The 0.3 threshold means the same as before.

## Exact vs approximate search

- **Exact**: compute the distance to every row, sort, take k. Always right; the cost grows with the number of rows.
- **HNSW** (used here): a layered graph of nearest-neighbour links. The search starts in the sparse top layer and steps down to the dense bottom layer, like flying to a city, driving to the street, walking to the house. It's fast but approximate, measured as **recall@k** (how many of the true top k it returned).
  - `m` (links per node, default 16) and `ef_construction` (default 64) set quality at build time.
  - `hnsw.ef_search` (default 40) is the number of candidates kept per query. Higher means better recall and slower queries. A query with `LIMIT` above `ef_search` returns at most `ef_search` rows, so `store.search` sets it to at least `top_k`.
- **IVFFlat**: k-means clusters, searching only the nearest `probes` clusters. It builds faster with less memory, but has lower recall, and must be built *after* loading the data. Not used.
- **The index only serves the matching operator and query shape.** `vector_cosine_ops` serves `ORDER BY embedding <=> q LIMIT k`. `ORDER BY score DESC` gives the same ranking but is a full scan and sort (see the findings).
- **Filters + ANN:** a `WHERE` clause filters *after* the index returns its candidates, so a selective filter can leave fewer than k results. pgvector 0.8 has iterative scans for this; Postgres.app bundles **0.5.0**. This matters in Step 10.

## The indexing pipeline (`rag/store.py`)

- **Idempotent:** a SHA-256 hash per document, covering the text, the chunk settings and the embedding model name. Hashing only the text (the first version here) was a bug: re-ingesting with new chunk settings returned "unchanged" and kept the old chunks. Same hash: skip (no embedding). Different: delete and re-insert **in one transaction**, so readers never see half a document.
- **`ON DELETE CASCADE`:** deleting a document deletes its chunks.
- **`embedding_model` is stored per document.** Vectors from different models live in different spaces and give meaningless scores *without any error*. Changing the model means re-embedding everything.
- **Embed first, write second.** If embedding fails, the database is untouched.
- **Batch:** one `embed()` call per document and `executemany` for the rows. For bulk loads, binary `COPY` (used in the benchmark) is fastest.
- **`%s` placeholders, never f-strings with values.** Document text can't break or inject into the SQL. This matters once users upload files.
- **`with connect() as conn`** commits at the end of the block and rolls back on an exception. Step 08's API will use a connection pool instead of one connection per call.
- What's embedded is Step 03's winner: sentences up to 300 characters, split by headings, with the section path as a contextual header.

`answer(question)` without a chunk list now searches the database. With a list, it behaves as in Steps 02–03, so those pages are unchanged.

## Run

```bash
# Postgres.app running; DATABASE_URL in .env (this Mac: port 5433)
python steps/04_vector_store/vector_store.py   # about 3 minutes, mostly building the benchmark index
streamlit run app.py                           # page "04 · Vector store"
```

`init_db()` creates the database, extension, tables and index if missing, and is safe to run repeatedly.

## Findings

Run on 2026-12-01: Postgres 16.0 and pgvector 0.5.0 (Postgres.app) on an Apple Silicon Mac.

**Ingest (the handbook, 26 chunks):**

| Action | Result | Time | Chunk rows |
|---|---|---|---|
| first ingest | added | 106 ms | 26 |
| same text again | unchanged | 7 ms | 26 |
| one line changed | updated | 48 ms | 26 |
| original restored | updated | 45 ms | 26 |

**Database vs Step 03 in memory:** the same top 3 for all 5 test questions, with score differences of at most 3 × 10⁻⁷ (float32 rounding). Average search time: 43 ms in memory (re-embedding 26 chunks) vs 29 ms from the database (embedding one question + SQL).

**Exact vs HNSW** on 50,000 synthetic 384-dimension vectors (top 10, median of 50 queries):

| Method | ms per query | recall@10 | speed-up |
|---|---|---|---|
| exact (full scan) | 50.3 | 1.000 | — |
| HNSW ef_search=10 | 0.70 | 0.978 | 72× |
| HNSW ef_search=40 (default) | 0.79 | 1.000 | 63× |
| HNSW ef_search=100 | 1.17 | 1.000 | 43× |
| HNSW ef_search=200 | 2.96 | 1.000 | 17× |

Building the HNSW index on those 50,000 rows took **145 s**.

Observations, compared with the predictions:

1. **Idempotent ingest held.** An unchanged document costs one hash lookup (7 ms, no embedding), and a changed one is replaced without duplicate rows.
2. **The database gives exactly the same results as the in-memory search.** Same chunks, same order, same scores. Moving storage changed nothing about quality, only cost.
3. **The query-time saving is small here (43 → 29 ms) because 26 chunks embed quickly.** The point is how it scales: in-memory time grows with every chunk added, while the database search stays one question embedding (most of the 29 ms) plus about a millisecond of SQL with the index. At 200,000 chunks the in-memory approach would take minutes per question.
4. **Postgres used the HNSW index even for 26 rows.** I predicted it might choose a full scan because the table is tiny, but it didn't. Writing `ORDER BY score DESC` instead (same ranking, different expression) turned the plan into a `Sort` over every row. **The index is only used when the query is written in the exact shape it serves.**
5. **HNSW was 63× faster than exact search at the default ef_search, with perfect recall@10**, better than the ~0.9 I predicted. Recall dropped (0.978) only at ef_search=10. Caveat: the vectors are synthetic (unit vectors scattered around 500 random "topic" centres), and these clusters are well separated, which makes the search easy. Real embeddings overlap more, so expect recall somewhat below 1.0. Step 05's evaluation measures what matters in the end: whether the *answers* are right.
6. **Building the index is the real cost:** 145 s for 50,000 vectors, because pgvector 0.5 builds HNSW single-threaded (0.6+ builds in parallel). For bulk loads, load the data first and build the index after. Inserting row by row into an indexed table is slower overall.
7. **Exact search is fine at small scale:** 50 ms for 50,000 rows. For a few thousand chunks you could skip the index entirely. The index earns its place as the corpus grows.
