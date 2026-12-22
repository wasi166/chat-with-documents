# Step 08 — API with streaming responses

## The idea

Until now only Python code on this machine could use the RAG functions. An HTTP API lets any app ask a question, and **streaming** shows the answer while it is being written.

| Endpoint | Does | LLM |
|---|---|---|
| `POST /ask` | the whole answer as one JSON | yes |
| `POST /ask/stream` | the same as Server-Sent Events: `sources`, many `token`, then `done` or `error` | yes |
| `POST /search` | only the passages, for debugging | no |
| `GET /documents` | what is indexed | no |
| `GET /health` | 200 if it can answer, 503 if the database is unreachable | no |

Search settings are Step 07's decision: hybrid (weighted), 20 candidates, rerank, top 3, cosine ≥ 0.25.

## Run

```bash
uvicorn api.main:app --port 8010            # then http://127.0.0.1:8010/docs
python steps/08_api/api_demo.py             # starts its own server; free
python steps/08_api/api_demo.py --answers   # + streamed answers, 13 LLM calls
python -m pytest                            # 36 tests, fake LLM and database, a few seconds
```

Try the stream in a terminal (`-N` turns off curl's own buffering):

```bash
curl -N http://127.0.0.1:8010/ask/stream -H "Content-Type: application/json" -d '{"question": "How long is the notice period?"}'
```

## Design decisions

- **SSE, not WebSocket.** One question goes up, one answer streams down: plain HTTP is enough. It's a `POST`, so a browser reads it with `fetch`, not `EventSource` (GET only).
- **Search before the response starts.** The status code is sent first and can't be changed later. A dead database therefore gives a real 503, and only LLM failures become `error` events.
- **`done` carries the complete answer.** Citations are checked on the whole text, and a client should show this version. If the model declines partway, it replaces what was streamed.
- **Plain `def` endpoints.** Search and LLM calls block. FastAPI runs `def` in worker threads; in `async def` they would freeze every other request.
- **Stop the LLM when the client leaves.** Waiting for the next piece happens in a thread that can be abandoned; `close()` then kills the LLM process, which frees that thread.
- **Load models at startup** (`lifespan`), not on the first question.
- **One model run at a time** (a lock around the embedding model and the reranker), as several request threads share them.
- **Errors say little to the client, everything to the log.** Database and LLM messages can contain paths or connection details.
- **Local only.** No login until Step 10, so it listens on 127.0.0.1 and refuses other host names. The `claude-code` backend is for your own use; serving others needs the `api` backend.

FastAPI has its own SSE helper (`EventSourceResponse`). It wasn't used here because the 200 is sent before the endpoint's code runs, and a blocked LLM read couldn't be interrupted.

## Findings

### 1. Streaming gains little on short answers

Seconds after sending the question, median of 10 questions:

| Sources | First words | Finished |
|---|---|---|
| **0.14** | 1.83 | 2.12 |

- The words start only **0.29 s** before the end (0.84 s for the longest answer). Nearly all the wait is the LLM *starting*, and our answers are 1–3 sentences.
- The real gain is the **sources after 0.14 s** instead of a blank screen for 2 seconds.
- `/ask` took 2.55 and 2.66 s for two questions that finished in 1.97 and 2.17 s when streamed: the non-streaming path also waits for the CLI program to exit.

### 2. Every streamed answer had a split citation

In **10 of 10** answers at least one `[1]` arrived in two pieces (15 of 16 citations). Code that looks for citations piece by piece would miss almost all of them.

### 3. HTTP is almost free

The same search took 66–69 ms directly and 60–76 ms through the API, over two runs. The difference (+10 and −10 ms) is noise.

### 4. Several users at once

20 searches: 1.4 s one after another, 1.0 s with 10 at a time. But each one then takes about **400 ms instead of 66**, because they queue for the one embedding model and reranker. More throughput needs more server processes (each loads its own models) or batching.

### 5. A client that leaves stops the LLM

The LLM process was gone **133 ms** after the client disconnected. My first version of this test reported a leak that wasn't there: it counted a permanent Python helper process, and it dropped the event reader, which closed the connection before counting began.

### 6. Startup takes 8 to 12 seconds

That is the price of loading both models. Without `lifespan`, the first user would pay part of it.

### Predictions, checked

| Prediction | Result |
|---|---|
| Sources in under 150 ms | ✅ median 140 ms (slowest 170) |
| API adds under 20 ms | ✅ |
| First words at least 0.5 s before the end | ❌ 0.29 s: the answers are short |
| At least one split citation in 10 answers | ✅ in all 10 |
| LLM stops within a second of a disconnect | ✅ 133 ms |

## Limits

- The Anthropic API backend's streaming was only tested with a fake client: there is no API key here.
- No login, rate limit or cap on simultaneous LLM calls (Step 10). Each question is answered on its own, with no memory of the last one (Step 09).
- It searches every document in the database, for every caller.
- No keep-alive messages: a proxy with a short timeout could cut the connection while the LLM is thinking.

## Files

- `api/main.py`: endpoints, validation, SSE, error handling
- `rag/llm.py`: `stream()` and `TextStream` for both backends, `LLMError`
- `rag/answer.py`: `answer_from()`, `AnswerStream`
- `rag/embeddings.py`, `rag/rerank.py`: the locks
- `tests/test_api.py`, `ui/step_08_api.py`
