"""
Step 5 — Evaluation: score retrieval and answers against a golden question set.

Run (from the project root):
    python steps/05_evaluation/evaluate.py             # retrieval only: free, no LLM
    python steps/05_evaluation/evaluate.py --answers   # also answers + judge: up to ~54 LLM calls
    python steps/05_evaluation/evaluate.py --saved     # reprint the last saved answer run: free

Uses the handbook chunks in memory, so other documents in the database can't change the results.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag import evaluation as ev  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.store import CHUNK_OPTIONS  # noqa: E402

RESULTS = Path(__file__).with_name("results") / "answers.json"  # git-ignored
handbook = (ROOT / "data" / "handbook.md").read_text()
golden = ev.load_golden(handbook)
answerable = [g for g in golden if g.answerable]
dev = [g for g in golden if g.split == "dev"]
test = [g for g in golden if g.split == "test"]

# (label, strategy, by_headings)
CONFIGS = [
    ("fixed", "fixed", False),
    ("sentence", "sentence", False),
    ("recursive", "recursive", False),
    ("sentence+headings", "sentence", True),
    ("recursive+headings", "recursive", True),
]


def build(strategy, size, by_headings):
    return chunk_document(handbook, "handbook.md", strategy, size, by_headings=by_headings)


def show(label, avg):
    print(f"   {label:<34} hit {avg['hit']:.2f}   recall {avg['recall']:.2f}   "
          f"precision {avg['precision']:.2f}   MRR {avg['rr']:.2f}")


print(f"Golden set: {len(golden)} questions ({len(dev)} dev, {len(test)} test), {len(answerable)} answerable")

# --- 1. Retrieval: strategies and sizes, on dev ---------------------------------
print("\n=== 1. Retrieval on dev, k=3 ===")
for size in (150, 300, 600):
    for label, strategy, headings in CONFIGS:
        chunks = build(strategy, size, headings)
        avg, _ = ev.evaluate_retrieval(dev, ev.rank(dev, chunks), k=3)
        show(f"{label} {size} ({len(chunks)} chunks)", avg)

# --- 2. Current settings: k, headers, types --------------------------------------
current = chunk_document(handbook, "handbook.md", **CHUNK_OPTIONS)
with_headers = ev.rank(dev, current)
without_headers = ev.rank(dev, current, contextual_headers=False)
print(f"\n=== 2. Current settings {CHUNK_OPTIONS} on dev ===")
for k in (1, 3, 5, 10):
    show(f"k={k}", ev.evaluate_retrieval(dev, with_headers, k)[0])
avg, a = ev.evaluate_retrieval(dev, without_headers, 3)
show("k=3, no contextual headers", avg)
_, b = ev.evaluate_retrieval(dev, with_headers, 3)
for g in dev:
    if g.answerable and a[g.id]["recall"] != b[g.id]["recall"]:
        print(f"      flipped: {g.id} recall {a[g.id]['recall']:.1f} -> {b[g.id]['recall']:.1f} with headers: {g.question}")
print("   --- recall by question type, k=3 -> k=5")
_, five = ev.evaluate_retrieval(dev, with_headers, 5)
for kind in dict.fromkeys(g.type for g in dev if g.answerable):
    ids = [g.id for g in dev if g.type == kind]
    print(f"      {kind:<12} {sum(b[i]['recall'] for i in ids) / len(ids):.2f} -> "
          f"{sum(five[i]['recall'] for i in ids) / len(ids):.2f}  ({len(ids)} questions)")

# --- 3. Threshold ------------------------------------------------------------------
print("\n=== 3. Threshold sweep on dev, k=3 ===")
print(f"   {'threshold':>9} {'recall':>8} {'related let through':>21} {'unrelated let through':>23}")
for row in ev.threshold_sweep(dev, with_headers, 3, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
    print(f"   {row['threshold']:>9.1f} {row['recall']:>8.2f} {row['related let through']:>21.2f} "
          f"{row['unrelated let through']:>23.2f}")

# --- 4. Held-out test questions ----------------------------------------------------
print("\n=== 4. Current settings on the held-out test questions, k=3 ===")
show("test", ev.evaluate_retrieval(test, ev.rank(test, current), 3)[0])

# --- 5. Answers (LLM) ----------------------------------------------------------------
rows = []
if "--saved" in sys.argv:
    rows = json.loads(RESULTS.read_text())
elif "--answers" in sys.argv:
    print("\n=== 5. Answers: generating and judging ===")
    RESULTS.parent.mkdir(exist_ok=True)
    for g in golden:
        row = ev.evaluate_answer(g, current)
        rows.append(row)
        RESULTS.write_text(json.dumps(rows, indent=2))  # after each one: a crash keeps the rest
        print(f"   {g.id} {g.type:<11} {ev.failure_kind(row) or 'ok':<34} {row.get('answer', row['error'])[:90]}", flush=True)

if rows:
    print(f"\n=== 6. Answer scores ({len(rows)} questions) ===")
    for name, subset in (("dev", "dev"), ("test", "test"), ("all", None)):
        part = [r for r in rows if subset in (None, r["split"])]
        print(f"\n   [{name}]")
        for metric, (passed, total) in ev.summarize(part).items():
            low, high = ev.wilson(passed, total)
            print(f"      {metric:<32} {passed}/{total}   95% interval {low:.0%}-{high:.0%}")
    print("\n   Failures:")
    for r in rows:
        if kind := ev.failure_kind(r):
            print(f"      {r['id']} [{kind}] {r['question']}\n         answer: {r.get('answer')}\n         judge:  {r.get('reason')}")
    print(f"\n   Saved to {RESULTS.relative_to(ROOT)}")
