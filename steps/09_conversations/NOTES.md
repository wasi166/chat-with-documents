# Step 09 — Conversation history and follow-up questions

## The idea

People ask follow-ups: "How much notice do I have to give for **it**?" Search only sees that one sentence, so it finds the notice period for *resigning*, not for parental leave. Giving the chat history to the answering LLM doesn't help, because **search runs before the LLM**.

So a follow-up is first rewritten into a question that stands alone (*query rewriting*):

```
history + "And part-timers?"
   └─ small LLM call ─▶ "How many vacation days do part-time employees get?"
                           └─ search, rerank ─▶ passages ─▶ answer (sees the history too)
```

## How it's built

- **`rag/conversation.py`**
  - `rewrite_question(history, question)`: no LLM call when there is no history. The output is checked (`clean_rewrite`): if it isn't one sensible line, the original question is searched.
  - `format_history()`: the last **3** exchanges, old answers cut to 500 characters, inside `<conversation>` tags with `<` and `>` escaped, so typed text can't close a tag.
  - Storage: `conversations` (random UUID) and `messages` (question, the rewrite that was searched, answer).
- **`rag/answer.py`**: the answer prompt gets the history block and one extra rule: history is for understanding the question, never a source of facts. The LLM still answers the **original** question, so it can recover from an imperfect rewrite.
- **API**: `POST /conversations`, `GET`/`DELETE /conversations/{id}`; `/ask` and `/ask/stream` take an optional `conversation_id`. A follow-up stream starts with a `rewritten` event.
- The rewriter uses a smaller model (`FAST_MODEL`: Haiku).

## Run

```bash
python steps/09_conversations/conversations.py              # free
python steps/09_conversations/conversations.py --rewrites   # about 40 short LLM calls
python steps/09_conversations/conversations.py --saved      # reprint the last rewrite run
python steps/09_conversations/conversations.py --chat       # a 5-turn conversation through the API, 9 calls
python -m pytest                                            # 55 tests
```

## Data

`data/golden_conversations.json`: 20 follow-ups with their history (11 dev, 9 test), written before any rewriter was run: 8 with a pronoun ("it", "those"), 6 shortened ("And in Berlin?"), 4 topic switches that must **not** be rewritten, 2 whose answer isn't in the documents. Each has a hand-written standalone version: the best a rewriter can do.

## Findings

### 1. Follow-ups break search; rewriting fixes it completely

Evidence in the top 3 (right chunk first), 18 answerable questions:

| What is searched | first | top 3 | missed |
|---|---|---|---|
| the follow-up as typed | 0.50 | 0.50 | 9 of the 14 real follow-ups |
| previous question + follow-up (no LLM) | 0.72 | 0.94 | c16, a topic switch |
| **rewritten by an LLM** (Haiku or Opus) | 0.94 | **1.00** | none |
| rewritten by hand (the ceiling) | 0.94 | 1.00 | none |

- As typed, only the 4 topic switches and 5 lucky follow-ups work. Of the 14 real follow-ups, 9 fail.
- The LLM rewrites reached the ceiling on dev (1.00) and on test (1.00).

### 2. A free trick gets most of the way

Searching "previous question + follow-up" needs no LLM and found the evidence for all 14 real follow-ups. Its weaknesses: the right chunk is first less often (0.72), and it **breaks topic switches**: "parental leave… How long must passwords be?" lost the password passage. It can't know when the old topic no longer applies; the LLM can.

### 3. Topic switches were left alone

All 4 switches came back unchanged from both models (8 of 8). The prompt rule "if the question is already complete, return it unchanged" was enough here.

### 4. The rewrite costs about 1.9 seconds

A 5-turn conversation through the API (two runs):

| | First words after |
|---|---|
| first question (no rewrite) | 1.85 s |
| follow-ups | 3.5–4.8 s |

The `rewritten` event arrives after 1.85–2.0 s. It doubles the wait, for 14 output tokens: nearly all of it is the LLM call *starting*.

### 5. The smaller model wasn't faster here

Haiku: 1.97 s median. Opus: 2.12 s. Same retrieval quality. Through the Claude Code CLI, starting the program dominates, so the model barely matters. Through the paid API the gap should be larger, but that isn't measured here. Haiku stays the default: same result, cheaper.

### 6. The rewrites, read one by one

- Good: "And 6204?" → "What does ERR-6204 mean?"; "Will they erase it?" → "Will IT erase my work laptop if I lose it?"
- Haiku sometimes carries extra history along: "Does the **$1,500 per year** learning budget cover conference flights?" Harmless for search here.
- Unanswerable follow-ups get a sensible rewrite ("Which printer model is affected by ERR-6441?") and the answer is still "I don't know".

### 7. The window keeps the prompt small

History sent to the LLM: 152 characters after 1 turn, about 385 after 3, and still about 385 after 20.

### Predictions, checked

| Prediction | Result |
|---|---|
| As typed: evidence in the top 3 for under 30% | ❌ 50% overall (36% of the real follow-ups, 30% on dev) |
| LLM rewrites reach ≥ 90% of hand-written ones | ✅ 100% |
| At least one topic switch gets wrongly rewritten | ❌ 0 of 8 |
| A follow-up takes ≥ 1.5 s longer to its first words | ✅ about 1.8 s |
| The first question costs nothing extra | ✅ no LLM call, `rewrite_ms` 0 |

## Limits

- 20 conversations, written by me in clean English, mostly one turn deep. Real users write messier follow-ups.
- Only retrieval was scored. The 10 answers in the chat runs were read by hand (all right), not judged.
- No login: whoever knows a conversation id can read it. The id is a random UUID, but real protection comes in Step 10.
- Old conversations are never deleted automatically.
- If the client leaves during the rewrite, that short LLM call still finishes.
- Ideas not built: run the rewrite and an as-typed search in parallel; skip the rewrite when the question has no pronoun and is long.

## Files

- `rag/conversation.py`, `rag/schema.sql` (two tables)
- `rag/answer.py`: `history` argument, `HISTORY_RULE`; `rag/llm.py`: `FAST_MODEL`
- `rag/evaluation.py`: `Conversation`, `load_conversations()`
- `api/main.py`: conversation endpoints, `rewritten` event
- `tests/test_conversation.py` (19 tests), `ui/step_09_chat.py`, `data/golden_conversations.json`
