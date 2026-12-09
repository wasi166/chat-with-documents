"""
Step 6 — Hybrid search: dense (meaning) + BM25 (words), merged by rank (RRF) or by score.

Run (from the project root):
    python steps/06_hybrid_search/hybrid.py

Retrieval only, so no LLM calls. Searches the handbook and the IT error-code reference
together, in memory. Part 9 also uses Postgres (skipped if it isn't running).
"""

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag import evaluation as ev  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.embeddings import embed  # noqa: E402
from rag.hybrid import min_max, rrf  # noqa: E402
from rag.keyword import BM25, tokenize  # noqa: E402
from rag.store import CHUNK_OPTIONS  # noqa: E402

SOURCES = ["handbook.md", "it_error_codes.md"]
documents = {s: (ROOT / "data" / s).read_text() for s in SOURCES}
chunks = [c for s, text in documents.items() for c in chunk_document(text, s, **CHUNK_OPTIONS)]
golden = ev.load_golden(documents)
dev = [g for g in golden if g.split == "dev"]
test = [g for g in golden if g.split == "test"]
texts = [c.embedding_text for c in chunks]

# Tokenizer variants, from plain to full.
PLAIN = {"stopwords": False, "stemming": False, "code_parts": False}
VARIANTS = [
    ("plain", PLAIN),
    ("+ stopwords", {**PLAIN, "stopwords": True}),
    ("+ stopwords + stemming", {**PLAIN, "stopwords": True, "stemming": True}),
    ("+ stopwords + stemming + code parts", {}),  # the defaults: everything on
]

# The search methods compared throughout.
METHODS = {
    "dense": {"mode": "dense"},
    "keyword": {"mode": "keyword"},
    "hybrid rrf": {"mode": "hybrid", "fusion": "rrf"},
    "hybrid weighted": {"mode": "hybrid", "fusion": "weighted"},
}


def scores(questions, rankings, k):
    """(hit@1, recall@k, MRR, ids missed at k) over the answerable questions."""
    at1, _ = ev.evaluate_retrieval(questions, rankings, 1)
    atk, per = ev.evaluate_retrieval(questions, rankings, k)
    return at1["hit"], atk["recall"], atk["rr"], [i for i, m in per.items() if m["recall"] < 1]


def show(label, questions, rankings, k=3):
    hit1, recall, mrr, missed = scores(questions, rankings, k)
    print(f"   {label:<42} hit@1 {hit1:.2f}   recall@{k} {recall:.2f}   MRR {mrr:.2f}   missed {missed}")


def name(chunk):
    return chunk.section.split(" > ")[-1]


print(f"{len(chunks)} chunks from {len(SOURCES)} documents; {len(golden)} questions "
      f"({len(dev)} dev, {len(test)} test), {sum(g.answerable for g in golden)} answerable")

# --- 1. The tokenizer ------------------------------------------------------------------
print("\n=== 1. What BM25 counts ===")
for text in ["What does ERR-4031 mean?", "I keep getting error 4031", "Business class flights"]:
    print(f"   {text!r}")
    print(f"      plain: {tokenize(text, **PLAIN)}")
    print(f"      full:  {tokenize(text)}")
full, plain = BM25(texts), BM25(texts, **PLAIN)
print("   --- rarity weights (IDF) over all chunks; N =", len(chunks), "(stopwords from the plain tokenizer)")
for word, model in [("the", plain), ("does", plain), ("err", full), ("vpn", full), ("certificate", full),
                    ("vacation", full), ("err-6140", full), ("6140", full)]:
    n = sum(word in c for c in model.counts)
    print(f"      {word:<12} in {n:>2} chunks   IDF {model.idf[word]:.2f}")

# --- 2. Tokenizer choices -----------------------------------------------------------------
print("\n=== 2. BM25 alone, tokenizer choices, dev ===")
for label, options in VARIANTS:
    show(label, dev, ev.rank(dev, chunks, mode="keyword", token_options=options))

# --- 3. Dense vs keyword vs hybrid ------------------------------------------------------------
print("\n=== 3. Dense vs BM25 vs hybrid (RRF: k=60, equal weights; weighted: BM25 x 0.25) ===")
rankings = {label: ev.rank(golden, chunks, **options) for label, options in METHODS.items()}
for split, questions in (("dev", dev), ("test", test)):
    print(f"   [{split}]")
    pick = [i for i, g in enumerate(golden) if g.split == split]
    for mode, ranked in rankings.items():
        show(mode, questions, [ranked[i] for i in pick])

print("   --- by question type, dev + test together (nothing is tuned here), recall@3 / hit@1")
types = list(dict.fromkeys(g.type for g in golden if g.answerable))
print(f"      {'type':<12} {'n':>2}   " + "   ".join(f"{m:<15}" for m in rankings))
for kind in types:
    pick = [i for i, g in enumerate(golden) if g.type == kind]
    cells = []
    for ranked in rankings.values():
        hit1, recall, _, _ = scores([golden[i] for i in pick], [ranked[i] for i in pick], 3)
        cells.append(f"{recall:.2f} / {hit1:.2f}")
    print(f"      {kind:<12} {len(pick):>2}   " + "   ".join(f"{c:<15}" for c in cells))

# --- 4. Every code, three ways of asking ---------------------------------------------------------
codes = re.findall(r"^(ERR-\d{4}) means", documents["it_error_codes.md"], re.M)
FORMS = ["{code}", "What does {code} mean?", "I keep getting error {number}, what is it?"]
print(f"\n=== 4. All {len(codes)} codes x {len(FORMS)} phrasings: is the right code in the top result? ===")
code_questions = [
    ev.Golden(f"{code}/{f}", "all", "code", form.format(code=code, number=code[4:]), [f"{code} means"], "", "it_error_codes.md")
    for f, form in enumerate(FORMS) for code in codes
]
code_rankings = {label: ev.rank(code_questions, chunks, **options) for label, options in METHODS.items()}
for f, form in enumerate(FORMS):
    pick = [i for i, q in enumerate(code_questions) if q.id.endswith(f"/{f}")]
    cells = []
    for label, ranked in code_rankings.items():
        hit1, recall, _, _ = scores([code_questions[i] for i in pick], [ranked[i] for i in pick], 3)
        cells.append(f"{label} {hit1 * len(pick):>2.0f} / {recall * len(pick):>2.0f}")
    print(f"   {form!r} (top 1 / top 3 of {len(pick)})\n      " + "   ".join(cells))

# --- 5. RRF settings (tuned on dev only) -----------------------------------------------------------
print("\n=== 5. Fusion settings, tuned on dev only ===")
for k in (1, 10, 60, 100):
    for weight in (0.5, 1.0, 2.0):
        show(f"rrf k={k:<3} BM25 weight {weight}", dev,
             ev.rank(dev, chunks, mode="hybrid", fusion="rrf", rrf_k=k, keyword_weight=weight))
for weight in (0.1, 0.25, 0.5, 1.0, 2.0):
    show(f"weighted, BM25 weight {weight}", dev, ev.rank(dev, chunks, mode="hybrid", fusion="weighted", keyword_weight=weight))

print("\n   --- RRF arithmetic: how much rank 1 beats rank 2 and rank 10")
for k in (1, 60):
    print(f"      k={k:<3} rank 1: {1 / (k + 1):.4f}   rank 2: {1 / (k + 2):.4f}   rank 10: {1 / (k + 10):.4f}")

# --- 6. Where hybrid lost: one worked example --------------------------------------------------------
print("\n=== 6. Inside one fusion ===")
dense_vectors = embed(texts)
for qid in ("q12", "q41"):
    g = next(x for x in golden if x.id == qid)
    sims = dense_vectors @ embed([g.question])[0]
    dense_order = [int(j) for j in np.argsort(-sims)]
    bm25 = full.rank(g.question)
    keyword_order = [i for i, _ in bm25]
    d01, k01 = min_max([(i, sims[i]) for i in dense_order]), min_max(bm25)
    fused = rrf([dense_order, keyword_order])
    right = [i for i in dense_order if any(ev.norm(e) in ev.norm(chunks[i].text) for e in g.evidence)][0]
    print(f"   {qid}: {g.question}   BM25 words: {full.question_words(g.question)}")
    for i in list(dict.fromkeys([i for i, _ in fused[:3]] + [right])):
        b = keyword_order.index(i) + 1 if i in keyword_order else None
        print(f"      {'*' if i == right else ' '} dense #{dense_order.index(i) + 1:<2} BM25 {'#' + str(b) if b else 'none':<4} "
              f"RRF {dict(fused)[i]:.4f} (#{[x for x, _ in fused].index(i) + 1:<2})  "
              f"weighted {d01[i]:.2f} + 0.25 x {k01.get(i, 0):.2f} = {d01[i] + 0.25 * k01.get(i, 0):.2f}   "
              f"{name(chunks[i])}: {chunks[i].text[:40]}")
    weighted_order = sorted(range(len(chunks)), key=lambda i: -(d01[i] + 0.25 * k01.get(i, 0)))
    print(f"      * = the chunk with the evidence: fused #{[x for x, _ in fused].index(right) + 1} by RRF, "
          f"#{weighted_order.index(right) + 1} by weighted")

# --- 7. The threshold, in hybrid mode -----------------------------------------------------------------
print("\n=== 7. Threshold on dev: does the 0.3 cosine threshold drop what hybrid finds? ===")
for label in ("dense", "hybrid rrf", "hybrid weighted"):
    ranked = ev.rank(dev, chunks, **METHODS[label])
    for row in ev.threshold_sweep(dev, ranked, 3, [0.0, 0.2, 0.3, 0.4]):
        print(f"   {label:<15} threshold {row['threshold']:.1f}   recall {row['recall']:.2f}   "
              f"related let through {row['related let through']:.2f}   unrelated {row['unrelated let through']:.2f}")
low = [(g.id, g.question, max(s for c, s in r[:3] if any(ev.norm(e) in ev.norm(c.text) for e in g.evidence)))
       for label in ("hybrid rrf", "hybrid weighted") for g, r in zip(golden, rankings[label]) if g.answerable
       and any(any(ev.norm(e) in ev.norm(c.text) for e in g.evidence) for c, _ in r[:3])]
print("   --- evidence chunks hybrid found but the threshold would drop (cosine < 0.3), all questions:")
for qid, question, score in sorted(set(low), key=lambda x: x[2]):
    if score < 0.3:
        print(f"      {qid} cos {score:.3f}  {question}")

# --- 8. A second document changes the first one's results ----------------------------------------------
print("\n=== 8. Handbook questions: handbook alone vs both documents (dense, k=3) ===")
handbook_q = [g for g in golden if g.source == "handbook.md"]
alone = [c for c in chunks if c.source == "handbook.md"]
show("dense, handbook chunks only", handbook_q, ev.rank(handbook_q, alone))
show("dense, both documents", handbook_q, ev.rank(handbook_q, chunks))
show("hybrid rrf, both documents", handbook_q, ev.rank(handbook_q, chunks, mode="hybrid"))
show("hybrid weighted, both documents", handbook_q, ev.rank(handbook_q, chunks, mode="hybrid", fusion="weighted"))

# --- 9. Postgres full-text search ------------------------------------------------------------------------
print("\n=== 9. Postgres full-text search vs our BM25 (keyword only, k=3) ===")
try:
    from rag import store

    store.init_db()
    for source, text in documents.items():
        store.ingest(text, source)
except Exception as error:  # noqa: BLE001 - any connection problem: skip this part
    print(f"   skipped: Postgres not reachable ({type(error).__name__}). Start Postgres.app and re-run.")
else:
    for question in ["What does ERR-4031 mean?", "I keep getting error 4031", "Can I sit in a better cabin on a long flight?"]:
        print(f"   {question!r}\n      all: {store.to_tsquery(question, 'all')}\n      any: {store.to_tsquery(question, 'any')}")
    answerable = [g for g in golden if g.answerable]
    for match in ("all", "any"):
        per = {g.id: ev.retrieval_metrics(g.evidence, [s.chunk.text for s in store.keyword_search(g.question, 3, match, SOURCES)])
               for g in answerable}
        recall = np.mean([m["recall"] for m in per.values()])
        empty = sum(not store.keyword_search(g.question, 3, match, SOURCES) for g in answerable)
        print(f"   Postgres ts_rank, match {match:<3}  recall@3 {recall:.2f}   no result at all: {empty}/{len(answerable)}")
    show("our BM25 (same questions, all splits)", answerable, ev.rank(answerable, chunks, mode="keyword"))
    for f, form in enumerate(FORMS):
        pick = [q for q in code_questions if q.id.endswith(f"/{f}")]
        hits = [ev.retrieval_metrics(q.evidence, [s.chunk.text for s in store.keyword_search(q.question, 3, "any", SOURCES)])
                for q in pick]
        top1 = [ev.retrieval_metrics(q.evidence, [s.chunk.text for s in store.keyword_search(q.question, 1, "any", SOURCES)])
                for q in pick]
        print(f"   Postgres any, {form!r:<46} top 1: {sum(m['hit'] for m in top1):.0f}/{len(pick)}   "
              f"top 3: {sum(m['hit'] for m in hits):.0f}/{len(pick)}")
    print("   --- store.search() over the whole database (other documents in it compete too):")
    for label, options in METHODS.items():
        if label == "keyword":
            continue
        per = [ev.retrieval_metrics(g.evidence, [s.chunk.text for s in store.search(g.question, 3, 0.0, **options)])
               for g in answerable]
        print(f"      {label:<16} recall@3 {np.mean([m['recall'] for m in per]):.2f}")
