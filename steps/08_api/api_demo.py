"""
Step 8 — API: start the real server, call it over HTTP and time it.

Run (from the project root):
    python steps/08_api/api_demo.py             # free: no LLM calls
    python steps/08_api/api_demo.py --answers   # also streams real answers: 13 LLM calls

Needs Postgres. Starts its own server on port 8008 and stops it at the end.
"""

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `rag` and `api` can be imported when run as a script

from api.client import login  # noqa: E402

PORT = 8008
URL = f"http://127.0.0.1:{PORT}"
QUESTIONS = [
    "If I quit, do I get money for time off I never took?",
    "When can I take parental leave, and how much notice must I give?",
    "What does ERR-6104 mean and how do I fix it?",
    "Can I claim a beer with dinner on a work trip?",
    "How much can a hotel in Tokyo cost?",
    "Can I spend three months working from Spain?",
    "What does the company pay into my pension, and how can I increase that?",
    "I'm resigning from a permanent job. How much notice do I give, and when must I return my laptop?",
    "Which costs are reimbursed on a business trip, and which never are?",
    "How many sick days do I get per year?",
]


@contextmanager
def server(**env):
    """The API in its own process, ready to answer. Yields (process, seconds to start)."""
    start = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(PORT), "--log-level", "critical"],
        cwd=ROOT, env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        while True:
            if process.poll() is not None:
                sys.exit(f"The server stopped at startup. Is port {PORT} free?")
            try:
                httpx2.get(f"{URL}/health", timeout=5)
                break
            except httpx2.TransportError:
                time.sleep(0.1)
        yield process, time.perf_counter() - start
    finally:
        process.terminate()
        process.wait()


def read_events(response):
    """Yield (event, data) as each Server-Sent Event arrives."""
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            yield event, json.loads(line[6:])


def median_ms(function, n=30):
    times = []
    for i in range(n):
        start = time.perf_counter()
        function(QUESTIONS[i % len(QUESTIONS)])
        times.append((time.perf_counter() - start) * 1000)
    return np.median(times)


def children(pid):
    """Ids of the processes the server has started, such as running LLM calls."""
    return set(subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split())


with server() as (process, seconds), httpx2.Client(base_url=URL, timeout=200) as client:
    health = client.get("/health").json()
    print(f"Server ready after {seconds:.1f} s (both models loaded): {health}")
    if not health["database"]:
        sys.exit("Postgres isn't reachable. Start Postgres.app and check DATABASE_URL in .env.")
    client.headers.update(login(URL))  # since Step 10 the API needs a login: the demo user "sara"

    # --- 1. Plain requests ------------------------------------------------------------------
    print("\n=== 1. /search: what an answer would be based on ===")
    body = client.post("/search", json={"question": QUESTIONS[0]}).json()
    for s in body["sources"]:
        print(f"   [{s['n']}] rerank {s['rerank_score']:6.2f}  cosine {s['score']:.2f}  {s['document']}: {s['section']}")

    # --- 2. What HTTP costs -----------------------------------------------------------------------
    print("\n=== 2. The same search, called directly and through the API (median of 30) ===")
    from api.main import SEARCH
    from rag import store

    store.search("warm up", 3, **SEARCH)
    direct = median_ms(lambda q: store.search(q, 3, **SEARCH))
    through = median_ms(lambda q: client.post("/search", json={"question": q}))
    print(f"   direct {direct:.0f} ms   API {through:.0f} ms   difference {through - direct:+.0f} ms")

    # --- 3. Several users at once ---------------------------------------------------------------------
    print("\n=== 3. 20 searches, one after another and 10 at a time ===")

    def search(i):
        start = time.perf_counter()
        status = client.post("/search", json={"question": QUESTIONS[i % len(QUESTIONS)]}).status_code
        return status, (time.perf_counter() - start) * 1000

    for workers in (1, 10):
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(search, range(20)))
        print(f"   {workers:>2} at a time: all done in {time.perf_counter() - start:.2f} s, "
              f"median {np.median([ms for _, ms in results]):.0f} ms each, statuses {sorted({s for s, _ in results})}")

    # --- 4. Bad requests ---------------------------------------------------------------------------------
    print("\n=== 4. Bad requests are refused before any work is done ===")
    for bad in ({"question": "  "}, {"question": "x" * 50_000}, {"question": "ok", "top_k": 9999}):
        response = client.post("/ask", json=bad)
        print(f"   {str(bad)[:45]:<45}  {response.status_code}  {response.json()['detail'][0]['msg']}")

    if "--answers" in sys.argv:
        # --- 5. Streaming ---------------------------------------------------------------------------------
        print("\n=== 5. Streamed answers: seconds until sources / first text / end ===")
        rows, split = [], 0
        for question in QUESTIONS:
            start, seen, pieces = time.perf_counter(), {}, []
            with client.stream("POST", "/ask/stream", json={"question": question}) as response:
                for event, data in read_events(response):
                    seen.setdefault(event, time.perf_counter() - start)
                    if event == "token":
                        pieces.append(data["text"])
                    last = event, data
            if last[0] != "done":
                print(f"   failed: {last}")
                continue
            rows.append((seen["sources"], seen["token"], seen["done"]))
            whole = len(re.findall(r"\[\d+\]", "".join(pieces)))
            cut = whole - sum(len(re.findall(r"\[\d+\]", p)) for p in pieces)
            split += cut > 0
            print(f"   {seen['sources']:.2f} / {seen['token']:.2f} / {seen['done']:.2f}   {len(pieces):>2} pieces, "
                  f"{cut} of {whole} citations split   {last[1]['answer'][:70]!r}")
        a, b, c = np.median(rows, axis=0)
        print(f"   median {a:.2f} / {b:.2f} / {c:.2f}: the text starts {c - b:.2f} s before the end; "
              f"citations split in {split} of {len(rows)} answers; model {last[1]['model']}")

        print("\n   --- the same through /ask (nothing visible until the end)")
        for question in QUESTIONS[:2]:
            start = time.perf_counter()
            result = client.post("/ask", json={"question": question}).json()
            print(f"   {time.perf_counter() - start:.2f} s   {result['answer'][:80]!r}")

        # --- 6. The client leaves -----------------------------------------------------------------------------
        print("\n=== 6. The client leaves while the LLM is thinking ===")
        idle = children(process.pid)  # Python keeps a helper process of its own
        with client.stream("POST", "/ask/stream", json={"question": QUESTIONS[1]}) as response:
            events = read_events(response)  # keep it: dropping the reader closes the connection
            next(events)  # the sources have arrived
            time.sleep(0.5)
            running = children(process.pid) - idle
            print(f"   LLM processes while connected: {len(running)}")
        start = time.perf_counter()
        while children(process.pid) & running and time.perf_counter() - start < 10:
            time.sleep(0.01)
        left = children(process.pid) & running
        print(f"   after leaving: {len(left)}, after {(time.perf_counter() - start) * 1000:.0f} ms")

# --- 7. The database is down ------------------------------------------------------------------------------------
print("\n=== 7. A server that can't reach Postgres ===")
with server(DATABASE_URL="postgresql://localhost:1/nothing"), httpx2.Client(base_url=URL, timeout=30) as client:
    for method, path in [("GET", "/health"), ("POST", "/search"), ("POST", "/ask/stream")]:
        response = client.request(method, path, json={"question": "notice"} if method == "POST" else None)
        print(f"   {method:<4} {path:<12} {response.status_code}  {response.text}")
