# Step 06 — Hybrid search (dense + BM25)

## The idea

Dense search (embeddings, Steps 01–05) compares **meaning**. It's strong on paraphrases ("freelancers" vs "contractors") and weak on exact identifiers. To the model, `ERR-6140` is the pieces `er ##r - 61 ##40`, almost the same as `ERR-6104`. Keyword search compares **words**, so it has the opposite strengths. Hybrid search runs both and merges the two rankings.

| Question | Dense | Keyword (BM25) |
|---|---|---|
| "Do freelancers get medical cover?" | finds *Health insurance* | can't: no shared words |
| "What does ERR-6410 mean?" (28 similar codes) | right code first 12 of 28 times | right code first 28 of 28 times |

## BM25 in three ideas (`rag/keyword.py`)

score = for each question word in the chunk: **rarity × mentions (levelled off) × short-chunk bonus**

| Part | Setting | What it does | Example |
|---|---|---|---|
| IDF (rarity) | `ln(1 + (N − n + 0.5)/(n + 0.5))` | rare words weigh more | over 52 chunks: "the" 0.07, "err" 0.66, "vpn" 1.23, "err-6140" 3.05 |
| Saturation | k1 = 1.5 | 2nd, 3rd mention add less and less | 1 mention → 1.00, 2 → 1.43, 5 → 1.92, max 2.5 |
| Length | b = 0.75 | a match in a short chunk counts more | half the average length → 1.29, twice → 0.69 |

**The tokenizer decides more than the formula.** `tokenize()` lower-cases, drops stopwords, removes plurals (flights → flight), and keeps a code whole **and** in parts (`err-4031`, `err`, `4031`), so "error 4031" still matches.

## Fusion (`rag/hybrid.py`)

Cosine is at most 1 and BM25 has no upper limit, so the raw scores can't be added. There are two ways around that:

| | Reciprocal Rank Fusion (`rrf`) | Weighted score fusion (`weighted`) |
|---|---|---|
| Uses | positions only: `Σ weight / (60 + rank)` | scores rescaled to 0–1 (min-max), then `dense + 0.25 × bm25` |
| Tuning | none needed (k = 60 is the usual default) | the weight must be tuned on your own questions |
| Weak spot | a chunk missing from one list loses heavily | one unusual score can squash the rest |

The threshold always uses the **cosine score**, in every mode, so 0.3 still means the same thing.

**Postgres** (`rag/store.py`): a generated `tsvector` column (`to_tsvector('english', section || ' ' || text)`) with a GIN index. `keyword_search()` ranks with `ts_rank`, which is **not BM25**: there's no rarity weighting. `search(mode="hybrid")` fetches 20 candidates from each method and fuses them in Python.

## Run

```bash
python steps/06_hybrid_search/hybrid.py    # about 20 s, no LLM calls; part 9 needs Postgres
```

## Data

- `data/it_error_codes.md`: 28 error codes in four families (ERR-61xx VPN, 62xx sign-in, 63xx devices, 64xx network/email/printing), with deliberately similar numbers (6104, 6140, 6141, 6114, 6410, 6401...).
- The golden set grows to **46 questions** (30 dev, 16 test), each with a `source` field. The new types are `code-only` ("ERR-6140"), `code`, `code-number` ("error 6104"), `fix`, `symptom` (no code at all) and two codes that don't exist (ERR-6199, ERR-6420).
- Both documents are searched together: 52 chunks.

## Findings

### 1. Hybrid beats either method alone, but only with the right fusion

| recall@3 (hit@1) | dev, 25 answerable | test, 13 answerable |
|---|---|---|
| dense | 0.88 (0.64) | 0.92 (0.85) |
| keyword (BM25) | 0.92 (0.68) | 0.81 (0.85) |
| hybrid, RRF k=60 | 1.00 (0.80) | 0.85 (0.85) |
| **hybrid, weighted 0.25** | **1.00 (0.88)** | **1.00 (0.92)** |

Dense misses three code questions on dev; BM25 misses the paraphrases. RRF fixed dev but **lost two test questions that dense had** (q12, q44). Weighted fusion missed nothing on either split. The weight was chosen on dev (0.25 had the best dev hit@1, 0.88) and test was checked once.

### 2. By question type (all 38 answerable, recall@3 / hit@1)

| type | n | dense | keyword | hybrid rrf | hybrid weighted |
|---|---|---|---|---|---|
| paraphrase | 6 | 1.00 / 0.83 | 0.50 / 0.17 | 0.83 / 0.50 | 1.00 / 0.67 |
| code (handbook + codes) | 7 | 0.57 / 0.43 | 1.00 / 1.00 | 1.00 / 0.86 | 1.00 / 1.00 |
| code-only | 3 | 1.00 / 0.33 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| fix | 2 | 0.50 / 0.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| symptom (no code) | 3 | 1.00 / 1.00 | 0.67 / 0.00 | 0.67 / 0.67 | 1.00 / 1.00 |

This is the theory in numbers: keyword wins on identifiers and loses on paraphrases and symptoms. Hybrid weighted keeps both, except that paraphrase hit@1 drops from 0.83 to 0.67 (still in the top 3).

### 3. Every code, three phrasings (28 codes each, right code at #1 / in top 3)

| Phrasing | dense | keyword | hybrid rrf | hybrid weighted | Postgres `ts_rank` |
|---|---|---|---|---|---|
| "ERR-6140" | 14 / 24 | 28 / 28 | 25 / 28 | **28 / 28** | 28 / 28 |
| "What does ERR-6140 mean?" | 12 / 17 | 28 / 28 | 22 / 25 | **28 / 28** | 28 / 28 |
| "I keep getting error 6140, what is it?" | 14 / 24 | 14 / 28 | 22 / 28 | **24 / 28** | **2 / 5** |

- Dense puts the right code first only about **half** the time, as predicted.
- For "error 6140", BM25 alone falls to 14 at #1: the question shares only `6140` with the chunk, and some neighbours mention 6140 too (each code sits in two overlapping chunks). Fusion with dense lifts it to 24.

### 4. Why RRF lost q12 — a real worked example

"If I quit, do I get money for time off I never took?" The right chunk (*Final pay*) is **dense #1**, but it shares no word with the question, so BM25 doesn't list it:

| Chunk | dense | BM25 | RRF | weighted |
|---|---|---|---|---|
| Vacation | #2 | #2 | 1/62 + 1/62 = 0.0323 (#1) | 0.97 + 0.25 × 0.65 = 1.14 (#1) |
| **Final pay** (has the answer) | **#1** | none | 1/61 = 0.0164 (**#15**) | 1.00 + 0 = 1.00 (**#2**) |

BM25 lists every chunk sharing any word ("time", "off"), so almost every chunk gets two RRF votes, and **any chunk in both lists beats a #1 that is in only one**. Weighted fusion keeps how much better dense thought *Final pay* was, so it stays #2. No RRF setting tried on dev (k 1–100, BM25 weight 0.5–2) beat weighted fusion: the best dev hit@1 was 0.80, against 0.88. Cutting each list to its top 5 before fusing (checked separately) fixed q12 on test, but q44 still failed and dev hit@1 fell from 0.80 to 0.72.

### 5. The tokenizer: each choice measured (BM25 alone, dev)

| Tokenizer | hit@1 | recall@3 | missed |
|---|---|---|---|
| plain | 0.52 | 0.88 | q08, q10, q37 |
| + stopwords | 0.68 | 0.82 | q07, q08, q10, q18, q37 |
| + plural stemming | 0.64 | 0.84 | q07, q08, q10, q37 |
| + code parts | 0.68 | **0.92** | q07, q08 |

- Stopwords raise hit@1 but **cost recall@3** here. "does" has IDF 2.27 (only 5 chunks contain it), higher than "certificate" at 1.96, so in the plain version it wrongly pulls chunks up. Without it, though, some lucky matches disappear.
- Code parts fixed q37 ("error 6104") and q10.

### 6. Adding a document hurt the first one

Handbook questions, dense, k=3: handbook alone recall **1.00**; together with the error codes **0.96** (q21 "ERR-4031" lost to the 28 similar ERR-6xxx chunks). Hybrid weighted gets it back to 1.00. Every new document is new competition, and a golden set should be re-run when the corpus grows.

### 7. The threshold still works

The cosine threshold behaves identically in every mode: at 0.3, 2 of 3 "related" unanswerable questions get through and 0 of 3 unrelated ones, the same as Step 05. The only answer chunk the threshold drops in hybrid mode is q11 (cosine 0.295), the same known case from Step 05. The worry that hybrid would find a code and the threshold would throw it away didn't happen: for all 28 codes in all three phrasings, the right chunk scores at least 0.44 cosine.

### 8. Postgres full-text search

- **AND by default.** `websearch_to_tsquery` and `plainto_tsquery` require **every** word: "What does ERR-4031 mean?" becomes `'err' <-> '-4031' & 'mean'`. On our 38 questions: **26 got no result at all**, recall 0.32. Swapping `&` for `|` (`match="any"`) brings it to 0.92.
- **Codes become negative numbers.** The English parser reads `ERR-4031` as `err` + `-4031`, so "error 4031" (`4031`) never matches: **2 / 28 at #1**. Our tokenizer stores `err-4031`, `err` and `4031`.
- Overall, Postgres `any` (0.92) beat our BM25 (0.88) on recall@3. They differ on 4 questions (Postgres better on q07, q08, q20; ours on q10). Part of the reason is its Snowball stemmer: in q20 "resigning" becomes "resign", while ours only removes plurals. So the prediction that ts_rank would be worse holds for "error 6140" but not overall.
- `store.search()` over the **whole database** (with the user's service-architecture document competing): dense 0.89, hybrid rrf 0.95, hybrid weighted 0.97.

### Predictions, checked

| Prediction | Result |
|---|---|
| Hybrid lifts code questions from about 50% at #1 to nearly 100% | ✅ weighted: 28/28, 28/28, 24/28 (RRF: 25, 22, 22) |
| Symptom questions stay best with dense | ✅ dense 1.00/1.00, keyword 0.67/0.00; weighted ties dense, RRF drops |
| On the handbook, hybrid at best ties dense | ✅ ties when tuned (weighted); RRF loses q12 |
| BM25 weight 0.5 beats equal weights | ❌ for RRF, 1.0 was best on dev; the winner was a different fusion method |
| Postgres `ts_rank` worse on code questions | ½: only for "error 6140" (the `-6140` token); equal on the bare code |

### Decision

Hybrid search with **weighted fusion, BM25 weight 0.25**, is the best setting measured here (dev 1.00 / test 1.00 recall@3). It's available as `retrieve(..., mode="hybrid", fusion="weighted")`, `answer(..., mode=..., fusion=...)` and `store.search(..., mode=..., fusion=...)`. The default stays `dense` so Steps 02–05 behave as before; Step 08's API will use hybrid.

**Update from Step 07:** on 9 new, harder test questions weighted fusion fell to recall@3 0.89, while dense had 1.00. With a reranker on top, all three methods score the same.

**Caveat:** 38 answerable questions is small. The weight was tuned on 25. RRF is the safer choice when you have no golden set to tune with.

## Files

- `rag/keyword.py`: tokenizer, `BM25` (with per-word `contributions()` for the UI)
- `rag/hybrid.py`: `rrf()`, `min_max()`, `weighted()`, `combine()`
- `rag/answer.py`: `retrieve()` and `answer()` take `mode` and `fusion`
- `rag/store.py` + `schema.sql`: `tsv` column, GIN index, `keyword_search()`, `to_tsquery()`, hybrid `search()`
- `rag/evaluation.py`: questions about several documents; `rank()` takes the same modes
- `ui/step_06_hybrid_search.py`: the rankings side by side, with each fusion worked out
