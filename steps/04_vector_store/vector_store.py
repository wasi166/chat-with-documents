"""
Step 4 — Vector storage: embed chunks once, store them in Postgres + pgvector, search with SQL.

Setup (once):
    pip install "psycopg[binary]" pgvector
    start Postgres.app, then set DATABASE_URL in .env (check the port it shows)

Run (from the project root):
    python steps/04_vector_store/vector_store.py
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag import store  # noqa: E402
from rag.answer import retrieve  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.embeddings import embed  # noqa: E402

handbook = (ROOT / "data" / "handbook.md").read_text()
QUESTIONS = [
    "Can I keep holiday days I didn't use?",
    "Who is eligible for parental leave?",
    "Will the company pay for my visa?",
    "What should I do about error ERR-4031?",
    "How much can a hotel in Tokyo cost?",
]


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000  # milliseconds


def chunk_rows() -> int:
    with store.connect() as conn:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]


embed(["warm-up"])  # load the model now, so it isn't counted in the timings below

# --- 1. Indexing pipeline: idempotent ingest ---------------------------------
print("=== 1. Ingest ===")
store.init_db()
store.delete_document("handbook.md")  # start clean so the first ingest is an "add"
for label, text in [
    ("first ingest", handbook),
    ("same text again", handbook),
    ("one line changed", handbook.replace("16 weeks", "18 weeks")),
    ("original restored", handbook),
]:
    status, ms = timed(store.ingest, text, "handbook.md")
    print(f"   {label:<18} -> {status:<9} {ms:>7.0f} ms   chunk rows in the table: {chunk_rows()}")

# --- 2. Same results as in memory? ---------------------------------------------
print("\n=== 2. Database search vs Step 03 in-memory search ===")
chunks = chunk_document(handbook, "handbook.md", **store.CHUNK_OPTIONS)
memory_ms, db_ms = [], []
for question in QUESTIONS:
    in_memory, ms_memory = timed(retrieve, question, chunks, top_k=3, threshold=0.0)
    in_db, ms_db = timed(store.search, question, top_k=3)
    memory_ms.append(ms_memory)
    db_ms.append(ms_db)
    same = [s.chunk.index for s in in_memory] == [s.chunk.index for s in in_db]
    worst = max(abs(a.score - b.score) for a, b in zip(in_memory, in_db))
    print(f"   {question:<42} same top 3: {same}   largest score difference: {worst:.1e}")
print(f"   average time: in memory (re-embeds {len(chunks)} chunks) {np.mean(memory_ms):.0f} ms, "
      f"database (embeds the question only) {np.mean(db_ms):.0f} ms")

# --- 3. Does Postgres use the index? -------------------------------------------
print("\n=== 3. Query plans ===")
print("[ORDER BY embedding <=> q LIMIT k]")
print(store.explain_search(QUESTIONS[0]))
q = embed([QUESTIONS[0]])[0]
with store.connect() as conn:
    plan = conn.execute(
        """EXPLAIN SELECT c.text, 1 - (c.embedding <=> %s) AS score
           FROM chunks c ORDER BY score DESC LIMIT 3""",
        (q,),
    ).fetchall()
print("\n[ORDER BY score DESC LIMIT k] (same ranking, written differently)")
print("\n".join(row[0] for row in plan).split("Sort Key")[0].rstrip())

# --- 4. Exact vs HNSW at scale --------------------------------------------------
N, DIM, CLUSTERS, QUERIES, K = 50_000, 384, 500, 50, 10
print(f"\n=== 4. Exact vs HNSW on {N:,} synthetic vectors (top {K}, {QUERIES} queries) ===")
rng = np.random.default_rng(0)


def clustered(n):
    """Unit vectors around random topic centres: closer to real embeddings than pure noise."""
    points = centres[rng.integers(0, CLUSTERS, n)] + rng.normal(0, 0.6 / np.sqrt(DIM), (n, DIM))
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).astype(np.float32)


centres = rng.normal(size=(CLUSTERS, DIM))
centres /= np.linalg.norm(centres, axis=1, keepdims=True)
data, queries = clustered(N), clustered(QUERIES)

with store.connect() as conn:
    conn.execute("DROP TABLE IF EXISTS bench")
    conn.execute(f"CREATE TABLE bench (id int PRIMARY KEY, embedding vector({DIM}))")
    with conn.cursor().copy("COPY bench (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["int4", "vector"])  # binary COPY: the fastest way to bulk-load
        for i, vector in enumerate(data):
            copy.write_row((i, vector))
    conn.execute("SET maintenance_work_mem = '512MB'")
    _, build_ms = timed(conn.execute, "CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops)")
print(f"   loaded {N:,} rows, built the HNSW index in {build_ms / 1000:.1f} s")

BENCH_SQL = "SELECT id FROM bench ORDER BY embedding <=> %s LIMIT %s"


def run(conn, settings):
    for setting in settings:
        conn.execute(setting)
    ids, times = [], []
    for query in queries:
        rows, ms = timed(lambda: conn.execute(BENCH_SQL, (query, K)).fetchall())
        ids.append({r[0] for r in rows})
        times.append(ms)
    return ids, np.median(times)


with store.connect() as conn:
    truth, exact_ms = run(conn, ["SET enable_indexscan = off"])  # forces a full scan + sort
    print(f"   {'exact (full scan)':<24} {exact_ms:>7.2f} ms per query   recall@{K}: 1.000 (by definition)")
    for ef in (10, 40, 100, 200):
        found, ms = run(conn, ["SET enable_indexscan = on", f"SET hnsw.ef_search = {ef}"])
        recall = np.mean([len(f & t) / K for f, t in zip(found, truth)])
        print(f"   {f'HNSW ef_search={ef}':<24} {ms:>7.2f} ms per query   recall@{K}: {recall:.3f}   "
              f"({exact_ms / ms:.0f}x faster)")
    conn.execute("DROP TABLE bench")  # leave the database as we found it
