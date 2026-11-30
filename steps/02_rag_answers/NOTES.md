# Step 02 — Retrieval-augmented answers

## The idea

An LLM only knows what was in its training data. It has never seen your company's documents, so if you ask it "How many weeks of parental leave do we get?" it either says it doesn't know or makes up a plausible number (a **hallucination**).

**RAG** (Retrieval-Augmented Generation) fixes this without retraining anything:

1. **Retrieve**: find the passages most relevant to the question (step 01).
2. **Augment**: paste those passages into the prompt, next to the question.
3. **Generate**: the LLM writes an answer using only what's in the prompt.

The model's general skill (reading, combining facts, writing) comes from training. The facts come from your documents, fresh on every request.

## The pieces of the prompt

- **System prompt**: the rules. Answer only from the passages, cite them, say "I don't know" when they don't cover the question, keep it short.
- **Numbered passages** (`[1] ...`, `[2] ...`): numbering lets the model cite sources and lets us show users where each claim came from.
- **XML-style tags** (`<passages>...</passages>`): a clear boundary between documents and the question. This matters later, when documents come from users and may contain text that looks like instructions.

## Two ways to say "I don't know"

1. **Before the LLM**: if no passage scores above the threshold, skip the LLM call entirely. This is cheap and fast, and catches unrelated questions ("capital of France").
2. **Inside the LLM**: passages passed the threshold but don't actually answer the question ("How many sick days?" pulls in the vacation passages). The system prompt tells the model to say "I don't know" instead of guessing.

Both are needed. Similarity scores can't tell "on topic" from "answers the question".

## Two LLM backends

`rag/llm.py` is the only file that calls a model. `LLM_BACKEND` in `.env` picks how:

| | `claude-code` | `api` |
|---|---|---|
| How | runs `claude -p` (Claude Code headless) as a subprocess | Anthropic Python SDK |
| Billing | your Claude subscription (counts toward its usage limits) | pay per token, needs `ANTHROPIC_API_KEY` |
| Model | `opus` alias = newest Opus your Claude Code version knows | exact ID `claude-opus-5-5` |
| Control | model only | model, effort, `max_tokens`, fallbacks |
| Use for | learning locally | production, and any app other people use |

The CLI flags that turn Claude Code into a plain "prompt in, answer out" call: `--system-prompt` (replace its coding-agent prompt with our rules), `--tools ""` (no tools), `--output-format json`, `--no-session-persistence`. The prompt goes in through stdin, and `ANTHROPIC_API_KEY` is removed from the subprocess environment so it can't silently bill the API.

Because the rest of the code only calls `generate()`, switching backends changes nothing else. That's the point of keeping the LLM call in one file.

## Model settings (API backend)

- Model: `claude-opus-5-5`.
- `effort: "low"`: answering from 3 short passages needs little reasoning; low effort is faster and cheaper. Raise it if answers start missing details.
- `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`): if a safety classifier declines a request, the API retries it on a fallback model in the same call instead of failing.

## Run

```bash
cp .env.example .env    # LLM_BACKEND=claude-code by default; for the API, set api + your key
python steps/02_rag_answers/rag_answers.py
```

## What to observe

1. **LLM alone vs RAG**: same question, very different answer. Without documents the model can't know your policy.
2. **Citations**: each claim should end with `[n]`, matching a printed source.
3. **Combining passages**: the vacation carry-over question needs two passages; check that the answer uses both.
4. **Related but unanswerable** ("How many sick days?"): vacation passages pass the threshold, but the model should still say "I don't know".
5. **Unrelated** ("capital of France"): stopped by the threshold, no LLM call made.

## Findings

Run on 2026-11-30 with `LLM_BACKEND=claude-code` (`opus` alias resolved to Claude Opus 4.5, because Claude Code 2.1.12 is installed).

| Question | Retrieved (score) | Answer |
|---|---|---|
| Parental leave, **no documents** | none | "I don't have access to your company's HR policies..." |
| Parental leave, RAG | parental leave + 2 unrelated | "16 weeks ... after 6 months of service [1]" |
| Freelancers / medical cover | contractors passage | "No ... [1]" (works despite no shared words) |
| Unused vacation days | carry-over + accrual + travel | "Yes, up to 5 days [1]" |
| Sick days per year | 2 vacation passages (0.49, 0.43) | "I don't know based on the provided documents." |
| Capital of France | none above 0.3 | "I don't know" (LLM not called) |

Observations:
1. **Without documents the model refuses rather than invents** a number. Good behaviour, but useless: RAG is what makes it answer.
2. **Top k pulls in noise** (resignation notice for a parental leave question). The model ignored it and cited only the right passage. Weak retrieval is partly rescued by a good prompt, but each extra passage costs tokens and adds risk.
3. **The threshold can't do the LLM's job.** "Sick days" scored 0.49 against the vacation passages, well above the 0.3 threshold, so retrieval alone treated it as answerable. Only the system prompt's "I don't know" rule caught it. Both layers are needed.
4. **Cost and speed:** about 150-250 input tokens and 13-40 output tokens per question. Each `claude -p` call takes about 3-5 s, mostly CLI start-up; the whole script took 25 s.
5. Citations were always present and always pointed at the right passage.
