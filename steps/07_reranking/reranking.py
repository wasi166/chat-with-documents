"""
Step 7 — Reranking: a cross-encoder re-reads the best search results and reorders them.

Run (from the project root):
    python steps/07_reranking/reranking.py

Retrieval only, so no LLM calls. The first run downloads the reranker (91 MB).
Part 8 also uses Postgres (skipped if it isn't running).
"""

import re
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag import evaluation as ev  # noqa: E402
from rag.answer import retrieve  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.rerank import load_reranker, rerank_scores  # noqa: E402
from rag.store import CHUNK_OPTIONS  # noqa: E402

SOURCES = ["handbook.md", "it_error_codes.md"]
documents = {s: (ROOT / "data" / s).read_text() for s in SOURCES}
chunks = [c for s, text in documents.items() for c in chunk_document(text, s, **CHUNK_OPTIONS)]
base = ev.load_golden(documents)  # Steps 05-06
hard = ev.load_golden(documents, ev.GOLDEN_HARD_PATH)  # new: written before the reranker was run
everything = base + hard

METHODS = {
    "dense": {"mode": "dense"},
    "hybrid rrf": {"mode": "hybrid", "fusion": "rrf"},
    "hybrid weighted": {"mode": "hybrid", "fusion": "weighted"},
}


def metrics(questions, rankings, k=3):
    """(hit@1, recall@k, MRR over the top 10)"""
    at1 = ev.evaluate_retrieval(questions, rankings, 1)[0]["hit"]
    return at1, ev.evaluate_retrieval(questions, rankings, k)[0]["recall"], ev.evaluate_retrieval(questions, rankings, 10)[0]["rr"]


def first_rank(g, ranked):
    """Position of the first chunk with evidence, or None."""
    facts = [ev.norm(e) for e in g.evidence]
    return next((r for r, (c, _) in enumerate(ranked, 1) if any(f in ev.norm(c.text) for f in facts)), None)


def pick(questions, rankings, keep):
    pairs = [(g, r) for g, r in zip(questions, rankings) if keep(g)]
    return [g for g, _ in pairs], [r for _, r in pairs]


def name(chunk):
    return chunk.section.split(" > ")[-1]


print(f"{len(chunks)} chunks; {len(base)} earlier questions + {len(hard)} hard ones "
      f"({sum(g.answerable for g in everything)} answerable in total)")
before = {m: ev.rank(everything, chunks, **options) for m, options in METHODS.items()}
after = {m: ev.rerank_rankings(everything, ranked) for m, ranked in before.items()}
hard_ids = {g.id for g in hard}

# --- 1. Inside the reranker -----------------------------------------------------------------
print("\n=== 1. The wrong #1s of Step 06: scores before and after (weighted hybrid) ===")
for qid in ("q07", "q12", "q13", "q37"):
    i = next(i for i, g in enumerate(everything) if g.id == qid)
    g, old, new = everything[i], before["hybrid weighted"][i], after["hybrid weighted"][i]
    print(f"   {qid}: {g.question}   right chunk #{first_rank(g, old)} -> #{first_rank(g, new)}")
    old_rank = {(c.source, c.index): r for r, (c, _) in enumerate(old, 1)}
    for r, (c, score) in enumerate(new[:3], 1):
        mark = "*" if first_rank(g, [(c, score)]) else " "
        print(f"      {mark} now #{r}, was #{old_rank[(c.source, c.index)]:<2} score {score:7.2f}  {name(c)}: {c.text[:60]!r}")

# --- 2. Before and after ------------------------------------------------------------------------
print("\n=== 2. Before -> after reranking 20 candidates: hit@1, recall@3, MRR ===")
for title, keep in [
    ("earlier questions, dev", lambda g: g.id not in hard_ids and g.split == "dev"),
    ("earlier questions, test", lambda g: g.id not in hard_ids and g.split == "test"),
    ("hard questions, dev", lambda g: g.id in hard_ids and g.split == "dev"),
    ("hard questions, test", lambda g: g.id in hard_ids and g.split == "test"),
    ("all questions", lambda g: True),
]:
    n = sum(g.answerable and keep(g) for g in everything)
    print(f"   [{title}: {n} answerable]")
    for m in METHODS:
        a, b = metrics(*pick(everything, before[m], keep)), metrics(*pick(everything, after[m], keep))
        print(f"      {m:<16} hit@1 {a[0]:.2f} -> {b[0]:.2f}   recall@3 {a[1]:.2f} -> {b[1]:.2f}   MRR {a[2]:.2f} -> {b[2]:.2f}")

# --- 3. Which questions moved --------------------------------------------------------------------
print("\n=== 3. Rank of the first right chunk, weighted hybrid -> reranked (only those that changed) ===")
for g, old, new in zip(everything, before["hybrid weighted"], after["hybrid weighted"]):
    if g.answerable:
        a, b = first_rank(g, old), first_rank(g, new)
        if a != b:
            print(f"   {'better' if (b or 99) < a else 'WORSE '} {g.id} {g.type:<11} #{a} -> #{b}   {g.question}")

print("   --- hit@1 question by question (better / worse), and the chance of a split this uneven by luck")
for m in METHODS:
    pairs = [(first_rank(g, o) == 1, first_rank(g, n) == 1) for g, o, n in zip(everything, before[m], after[m]) if g.answerable]
    better, worse = sum(b and not a for a, b in pairs), sum(a and not b for a, b in pairs)
    n = better + worse
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)  # two-sided sign test
    print(f"      {m:<16} {better} better, {worse} worse   p = {p:.3f}")

# --- 4. By question type ----------------------------------------------------------------------------
print("\n=== 4. hit@1 by question type (dev + test), weighted hybrid -> reranked ===")
for kind in dict.fromkeys(g.type for g in everything if g.answerable):
    a = metrics(*pick(everything, before["hybrid weighted"], lambda g: g.type == kind))
    b = metrics(*pick(everything, after["hybrid weighted"], lambda g: g.type == kind))
    print(f"   {kind:<12} {sum(g.type == kind for g in everything):>2}   {a[0]:.2f} -> {b[0]:.2f}")

codes = re.findall(r"^(ERR-\d{4}) means", documents["it_error_codes.md"], re.M)
print(f"   --- all {len(codes)} codes x 4 phrasings, right code at #1")
for form in ["{code}", "What does {code} mean?", "How do I fix {code}?", "I keep getting error {number}, what is it?"]:
    questions = [ev.Golden(c, "all", "code", form.format(code=c, number=c[4:]), [f"{c} means"], "", SOURCES[1]) for c in codes]
    cells = []
    for m, options in METHODS.items():
        ranked = ev.rank(questions, chunks, **options)
        a, b = metrics(questions, ranked)[0], metrics(questions, ev.rerank_rankings(questions, ranked))[0]
        cells.append(f"{m} {a * len(codes):.0f} -> {b * len(codes):.0f}")
    print(f"      {form!r:<46} " + "   ".join(cells))

# --- 5. How many candidates ------------------------------------------------------------------------------
print("\n=== 5. Candidates, dev questions (earlier + hard) ===")
is_dev = lambda g: g.split == "dev"  # noqa: E731
texts = [c.embedding_text for c in chunks]
load_reranker()
rerank_scores("warm up", texts)  # the first run on the GPU is slower
for m in METHODS:
    questions, ranked = pick(everything, before[m], is_dev)
    for n in (5, 10, 20, 50):
        hit1, recall, mrr = metrics(questions, ev.rerank_rankings(questions, ranked, n))
        print(f"   {m:<16} {n:>2} candidates   hit@1 {hit1:.2f}   recall@3 {recall:.2f}   MRR {mrr:.2f}")
print("   --- median time per question")
home = load_reranker().device
for device in dict.fromkeys([str(home), "cpu"]):
    load_reranker().to(device)
    rerank_scores("warm up", texts)
    cells = []
    for n in (5, 10, 20, 50):
        times = []
        for g in everything[:30]:
            start = time.perf_counter()
            rerank_scores(g.question, texts[:n])
            times.append(time.perf_counter() - start)
        cells.append(f"{n} pairs {np.median(times) * 1000:.0f} ms")
    print(f"      {device:<6} " + "   ".join(cells))
load_reranker().to(home)

# --- 6. The section header ------------------------------------------------------------------------------------
print("\n=== 6. What the reranker reads, dev, weighted hybrid, 20 candidates ===")
questions, ranked = pick(everything, before["hybrid weighted"], is_dev)
for label, text_of in [("section + text", lambda c: c.embedding_text), ("text only", lambda c: c.text)]:
    new = []
    for g, r in zip(questions, ranked):
        pool = [c for c, _ in r[:20]]
        s = rerank_scores(g.question, [text_of(c) for c in pool])
        new.append([(pool[i], s[i]) for i in np.argsort(-s)])
    print("   {:<16} hit@1 {:.2f}   recall@3 {:.2f}   MRR {:.2f}".format(label, *metrics(questions, new)))

# --- 7. Can its score say "not in the documents"? ---------------------------------------------------------------
print("\n=== 7. Best score per question: does it separate answerable from unanswerable? ===")


def auc(good, bad):
    """Chance that a random answerable question outscores a random unanswerable one (0.5 = coin flip)."""
    return float(np.mean([(g > b) + 0.5 * (g == b) for g in good for b in bad]))


best = {
    "cosine": [max(s for _, s in r) for r in before["dense"]],
    "rerank": [r[0][1] for r in after["hybrid weighted"]],
}
for label, values in best.items():
    group = {kind: [v for g, v in zip(everything, values) if (g.type if not g.answerable else "answerable") == kind]
             for kind in ("answerable", "related", "unrelated")}
    for kind, v in group.items():
        print(f"   {label}  {kind:<11} {len(v):>2} questions   min {min(v):6.2f}   median {np.median(v):6.2f}   max {max(v):6.2f}")
    print(f"   {label}  AUC: vs related {auc(group['answerable'], group['related']):.2f}, "
          f"vs unrelated {auc(group['answerable'], group['unrelated']):.2f}")
print("   --- answerable questions with the lowest rerank scores")
low = sorted((v, g.id, g.question) for g, v in zip(everything, best["rerank"]) if g.answerable)[:6]
for v, qid, question in low:
    print(f"      {v:6.2f}  {qid}  {question}")

print("   --- unanswerable questions, highest rerank score first")
for v, g, r in sorted(((v, g, r) for g, v, r in zip(everything, best["rerank"], after["hybrid weighted"]) if not g.answerable),
                      key=lambda x: -x[0]):
    print(f"      {v:6.2f}  {g.id}  {g.question}   <- {name(r[0][0])}: {r[0][0].text[:40]!r}")
print("   --- evidence in the final top 3 / related questions let through, with a threshold on each score")
n_yes, n_rel = sum(g.answerable for g in everything), sum(g.type == "related" for g in everything)
for label, cutoffs in [("cosine", (0.0, 0.25, 0.3, 0.35)), ("rerank", (-10.0, -8.0, -5.0, 0.0))]:
    for t in cutoffs:
        recall, through = 0.0, 0
        for g, old, new in zip(everything, before["hybrid weighted"], after["hybrid weighted"]):
            cosine = {(c.source, c.index): s for c, s in old}
            kept = [c.text for c, s in new[:3] if (cosine[(c.source, c.index)] if label == "cosine" else s) >= t]
            if g.answerable:
                recall += ev.retrieval_metrics(g.evidence, kept)["recall"]
            elif g.type == "related":
                through += bool(kept)
        print(f"      {label} >= {t:<5}   recall@3 {recall / n_yes:.2f}   related let through {through}/{n_rel}")

# --- 8. The real functions -------------------------------------------------------------------------------------------
print("\n=== 8. retrieve() and store.search() with rerank=True ===")
options = {"mode": "hybrid", "fusion": "weighted", "rerank": True}
for s in retrieve("If I quit, do I get money for time off I never took?", chunks, **options):
    print(f"   memory    rerank {s.rerank_score:6.2f}   cosine {s.score:.2f}   {name(s.chunk)}")
try:
    from rag import store

    store.init_db()
    for source, text in documents.items():
        store.ingest(text, source)
except Exception as error:  # noqa: BLE001 - any connection problem: skip this part
    print(f"   skipped: Postgres not reachable ({type(error).__name__}). Start Postgres.app and re-run.")
else:
    for s in store.search("If I quit, do I get money for time off I never took?", **options):
        print(f"   Postgres  rerank {s.rerank_score:6.2f}   cosine {s.score:.2f}   {name(s.chunk)}")
    answerable = [g for g in everything if g.answerable]
    for rerank in (False, True):
        hits = [[ev.retrieval_metrics(g.evidence, [s.chunk.text for s in store.search(
            g.question, k, 0.0, "hybrid", "weighted", rerank=rerank)]) for g in answerable] for k in (1, 3)]
        print(f"   whole database, rerank={rerank!s:<5}  hit@1 {np.mean([m['hit'] for m in hits[0]]):.2f}   "
              f"recall@3 {np.mean([m['recall'] for m in hits[1]]):.2f}")
