"""
Step 3 — Chunking: split a real document, then check which strategy retrieves best.

Retrieval only, no LLM: free and fast. The splitters themselves live in
rag/chunking.py (walked through in NOTES.md); this script compares them.

Run (from the project root):
    python steps/03_chunking/chunking.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag.answer import retrieve  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.embeddings import count_tokens, max_tokens  # noqa: E402

handbook = (ROOT / "data" / "handbook.md").read_text()
LIMIT = max_tokens()  # 256 for all-MiniLM-L6-v2

# (label, strategy, by_headings)
CONFIGS = [
    ("fixed", "fixed", False),
    ("sentence", "sentence", False),
    ("recursive", "recursive", False),
    ("sentence+headings", "sentence", True),
    ("recursive+headings", "recursive", True),
]
SIZE = 300  # small enough that boundaries matter; at 600 every strategy looks fine

# Each question has a phrase that must appear in a retrieved chunk for it to count
# as a hit. Several are built around a trap in the handbook.
QUESTIONS = [
    ("Can I keep holiday days I didn't use?", "can be carried over"),  # never says "vacation"
    ("Who is eligible for parental leave?", "6 months of service"),  # "This applies only..."
    ("Will the company pay for my visa?", "Visa fees"),  # inside a bullet list
    ("What should I do about error ERR-4031?", "ERR-4031 means"),  # deep in a long section
    ("Do I need a doctor's note when I'm sick?", "medical certificate"),
    ("How much can a hotel in Tokyo cost?", "$300 per night"),
    ("When do carried-over vacation days expire?", "expire on March 31"),
    ("How long is the notice period during probation?", "probation period it is 1 week"),
    ("Is business class allowed?", "Business class is allowed"),
]


def build(strategy, size, by_headings):
    return chunk_document(handbook, "handbook.md", strategy, size, by_headings=by_headings)


def stats(label, chunks):
    tokens = [count_tokens(c.embedding_text) for c in chunks]
    avg_chars = sum(len(c.text) for c in chunks) / len(chunks)
    over = sum(t > LIMIT for t in tokens)
    print(f"{label:<24} {len(chunks):>6} {avg_chars:>9.0f} {max(tokens):>10} {over:>9}")


def hit_rank(question, phrase, chunks, contextual_headers=True):
    """1-based rank of the first top-3 chunk containing the phrase, or None."""
    sources = retrieve(question, chunks, top_k=3, threshold=0.0, contextual_headers=contextual_headers)
    for rank, source in enumerate(sources, start=1):
        if phrase in source.chunk.text:
            return rank
    return None


def hits(chunks, contextual_headers=True):
    return sum(hit_rank(q, p, chunks, contextual_headers) is not None for q, p in QUESTIONS)


def mark(rank):
    return f"#{rank}" if rank else "miss"


# --- 1. What each strategy produces -------------------------------------------
print(f"=== 1. Chunk statistics at {SIZE} chars (the model reads at most {LIMIT} tokens) ===")
print(f"{'config':<24} {'chunks':>6} {'avg chars':>9} {'max tokens':>10} {'truncated':>9}")
built = {label: build(strategy, SIZE, h) for label, strategy, h in CONFIGS}
for label, chunks in built.items():
    stats(label, chunks)

print("\n--- Size sweep (sentence, no headings) ---")
for size in (150, 300, 600, 1500):
    stats(f"sentence {size}", build("sentence", size, False))

# --- 2. Look at the boundaries -----------------------------------------------
print("\n=== 2. Where chunks start and end ===")
for label in ("fixed", "sentence", "sentence+headings"):
    print(f"\n[{label}]")
    for chunk in built[label][2:4]:
        print(f"   section: {chunk.section!r}")
        print(f"   starts:  {chunk.text[:60]!r}")
        print(f"   ends:    {chunk.text[-60:]!r}")

# --- 3. Retrieval: is the right chunk in the top 3? --------------------------
print(f"\n=== 3. Is the answer in a top-3 chunk? ({SIZE} chars, #rank or miss) ===")
print(f"{'question':<42}" + "".join(f"{label:>20}" for label in built))
for question, phrase in QUESTIONS:
    row = f"{question[:41]:<42}"
    for chunks in built.values():
        row += f"{mark(hit_rank(question, phrase, chunks)):>20}"
    print(row)
print(f"{'hits':<42}" + "".join(f"{f'{hits(c)}/{len(QUESTIONS)}':>20}" for c in built.values()))

# --- 4. What the heading prefix is worth -------------------------------------
print("\n=== 4. Contextual headers: hits with text only vs with the heading path ===")
for size in (200, 300, 600):
    for label, strategy, by_headings in CONFIGS:
        if by_headings:
            chunks = build(strategy, size, True)
            print(f"   {label:<20} {size:>4} chars: text only {hits(chunks, False)}/{len(QUESTIONS)}, "
                  f"with header {hits(chunks, True)}/{len(QUESTIONS)}")

# --- 5. Chunk size vs hits ---------------------------------------------------
print("\n=== 5. Chunk size vs hits ===")
print(f"{'size':>6}" + "".join(f"{label:>20}" for label, _, _ in CONFIGS))
for size in (150, 200, 300, 600, 1500):
    row = f"{size:>6}"
    for label, strategy, by_headings in CONFIGS:
        row += f"{f'{hits(build(strategy, size, by_headings))}/{len(QUESTIONS)}':>20}"
    print(row)
