"""
Step 9 — Conversations: make follow-up questions searchable by rewriting them first.

Run (from the project root):
    python steps/09_conversations/conversations.py              # free: no LLM calls
    python steps/09_conversations/conversations.py --rewrites   # + LLM rewrites: about 50 short calls
    python steps/09_conversations/conversations.py --saved      # reprint the last rewrite run: free
    python steps/09_conversations/conversations.py --chat       # + a real conversation through the API: 7 calls

Searches the handbook and the error-code reference in memory, with Step 07's settings.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` can be imported when run as a script

from rag import evaluation as ev  # noqa: E402
from rag.answer import retrieve  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.conversation import format_history, rewrite_question  # noqa: E402
from rag.store import CHUNK_OPTIONS  # noqa: E402

RESULTS = Path(__file__).with_name("results") / "rewrites.json"  # git-ignored
SOURCES = ["handbook.md", "it_error_codes.md"]
SEARCH = {"mode": "hybrid", "fusion": "weighted", "rerank": True, "threshold": 0.25}  # as the API
documents = {s: (ROOT / "data" / s).read_text() for s in SOURCES}
chunks = [c for s, text in documents.items() for c in chunk_document(text, s, **CHUNK_OPTIONS)]
golden = ev.load_conversations(documents)
TYPES = list(dict.fromkeys(c.type for c in golden))


def found(conversation, query):
    """(right chunk first?, evidence in the top 3?, anything found?) when searching `query`."""
    texts = [s.chunk.text for s in retrieve(query, chunks, 3, **SEARCH)]
    if not conversation.answerable:
        return None, None, bool(texts)
    return (ev.retrieval_metrics(conversation.evidence, texts[:1])["hit"],
            ev.retrieval_metrics(conversation.evidence, texts)["recall"], bool(texts))


def report(label, queries, rows=golden):
    """One line: how well searching these queries finds the evidence."""
    scores = [found(c, queries[c.id]) for c in rows]
    yes = [s for s, c in zip(scores, rows) if c.answerable]
    cells = [f"{label:<34} first {np.mean([s[0] for s in yes]):.2f}   top 3 {np.mean([s[1] for s in yes]):.2f}  "]
    for kind in TYPES:
        part = [s for s, c in zip(scores, rows) if c.type == kind and c.answerable]
        if part:
            cells.append(f"{kind} {sum(s[1] for s in part):.0f}/{len(part)}")
    missed = [c.id for s, c in zip(scores, rows) if c.answerable and s[1] < 1]
    print("   " + "  ".join(cells) + f"   missed {missed}")


def same(a, b):
    return "".join(ch for ch in a.lower() if ch.isalnum()) == "".join(ch for ch in b.lower() if ch.isalnum())


print(f"{len(golden)} follow-up questions ({sum(c.split == 'dev' for c in golden)} dev, "
      f"{sum(c.split == 'test' for c in golden)} test): " + ", ".join(f"{sum(c.type == t for c in golden)} {t}" for t in TYPES))

# --- 1. Without any LLM -----------------------------------------------------------------
print("\n=== 1. What search finds for a follow-up (top 3 = evidence in the top 3) ===")
example = golden[0]
print(f"   example: {example.history[-1].question!r} -> {example.question!r}")
for label, query in [("as typed", example.question), ("rewritten by hand", example.standalone)]:
    top = retrieve(query, chunks, 1, **SEARCH)
    print(f"      {label:<18} finds: {top[0].chunk.section.split(' > ')[-1] if top else 'nothing'}")

as_typed = {c.id: c.question for c in golden}
glued = {c.id: f"{c.history[-1].question} {c.question}" for c in golden}  # no LLM: just add the last question
by_hand = {c.id: c.standalone for c in golden}
report("as typed", as_typed)
report("previous question + follow-up", glued)
report("rewritten by hand (the ceiling)", by_hand)

# --- 2. LLM rewrites ----------------------------------------------------------------------
MODELS = ["haiku", "opus"]
if "--rewrites" in sys.argv:
    saved = {}
    for model in MODELS:
        saved[model] = {}
        for c in golden:
            start = time.perf_counter()
            rewrite = rewrite_question(c.history, c.question, model=model)
            saved[model][c.id] = {"text": rewrite.question, "seconds": time.perf_counter() - start,
                                  "model": rewrite.llm.model, "output_tokens": rewrite.llm.output_tokens}
            print(f"   ... {model} {c.id}", end="\r")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(saved, indent=1))

if RESULTS.exists() and {"--rewrites", "--saved"} & set(sys.argv):
    saved = json.loads(RESULTS.read_text())
    print("\n=== 2. Rewritten by an LLM ===")
    for split in ("dev", "test"):
        rows = [c for c in golden if c.split == split]
        print(f"   [{split}: {sum(c.answerable for c in rows)} answerable]")
        report("as typed", as_typed, rows)
        for model in MODELS:
            report(f"rewritten by {model}", {i: r["text"] for i, r in saved[model].items()}, rows)
        report("rewritten by hand", by_hand, rows)
    for model in MODELS:
        runs = list(saved[model].values())
        print(f"   {model:<6} ({runs[0]['model']}): median {np.median([r['seconds'] for r in runs]):.2f} s per rewrite, "
              f"{np.mean([r['output_tokens'] for r in runs]):.0f} output tokens")

    print("\n   --- every rewrite (haiku | opus); * = the search then missed evidence")
    for c in golden:
        print(f"   {c.id} {c.type:<12} {c.question!r}")
        for model in MODELS:
            text = saved[model][c.id]["text"]
            _, recall, _ = found(c, text)
            note = "unchanged" if same(text, c.question) else ""
            print(f"       {'*' if recall is not None and recall < 1 else ' '} {model:<6} {text!r} {note}")

    print("\n   --- topic switches must come back unchanged")
    for model in MODELS:
        switches = [c for c in golden if c.type == "switch"]
        kept = sum(same(saved[model][c.id]["text"], c.question) for c in switches)
        print(f"   {model:<6} switches unchanged: {kept}/{len(switches)}")

    print("\n   --- the window: characters of history sent to the LLM after n turns")
    turns = golden[10].history * 10
    print("   " + "   ".join(f"{n} turns: {len(format_history(turns[:n]))}" for n in (1, 3, 10, 20)))
elif "--saved" in sys.argv:
    print("\nNo saved run yet: use --rewrites first.")

# --- 3. A real conversation through the API ---------------------------------------------------
if "--chat" in sys.argv:
    import os
    import subprocess

    import httpx2

    from api.client import login

    URL = "http://127.0.0.1:8009"
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8009", "--log-level", "critical"],
        cwd=ROOT, env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def read_events(response):
        """Yield (event, data) as each Server-Sent Event arrives."""
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                yield event, json.loads(line[6:])

    CHAT = [
        "How many weeks of paid parental leave are there?",
        "How much notice do I have to give for it?",
        "Can I split it up?",
        "What does ERR-6140 mean?",  # a new topic
        "Which model of router is it?",  # not in the documents
    ]
    print("\n=== 3. One conversation through the API (seconds: rewritten / sources / first words / done) ===")
    try:
        while True:  # wait until the server has loaded its models
            if process.poll() is not None:
                sys.exit("The server stopped at startup. Is port 8009 free?")
            try:
                httpx2.get(f"{URL}/health", timeout=5)
                break
            except httpx2.TransportError:
                time.sleep(0.2)
        with httpx2.Client(base_url=URL, timeout=200) as client:
            client.headers.update(login(URL))  # since Step 10 the API needs a login: the demo user "sara"
            conversation_id = client.post("/conversations").json()["conversation_id"]
            for question in CHAT:
                start, seen = time.perf_counter(), {}
                body = {"question": question, "conversation_id": conversation_id}
                with client.stream("POST", "/ask/stream", json=body) as response:
                    for event, data in read_events(response):
                        seen.setdefault(event, time.perf_counter() - start)
                        last = event, data
                times = " / ".join(f"{seen[e]:.2f}" if e in seen else "  - " for e in ("rewritten", "sources", "token", "done"))
                print(f"   {times}   {question!r}")
                if last[0] == "done":
                    print(f"        searched: {last[1]['standalone_question']!r}\n        answer:   {last[1]['answer'][:150]!r}")
                else:
                    print(f"        failed: {last}")
            stored = client.get(f"/conversations/{conversation_id}").json()["turns"]
            print(f"   stored turns: {len(stored)}; deleted: {client.delete(f'/conversations/{conversation_id}').status_code}")
    finally:
        process.terminate()
        process.wait()
