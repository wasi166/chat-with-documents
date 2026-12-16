# Step 07 — Reranking

## The idea

Search finds the right chunk but doesn't always put it first. Add a second, more careful stage:

```
all chunks --search--> 20 candidates --reranker--> best 3 --> LLM
            (aims for recall)          (aims for precision)
```

| | Search: bi-encoder | Reranker: cross-encoder |
|---|---|---|
| Reads | question and chunk separately, then compares two vectors | question and chunk together, as one text |
| Work done in advance | all chunk vectors, at ingest | nothing: one model run per pair, per question |
| Scales to | millions of chunks | a few dozen candidates |

**It can only reorder.** A chunk that isn't among the candidates can't come back.

Model: `cross-encoder/ms-marco-MiniLM-L6-v2` (91 MB, Apache 2.0, runs locally), trained on web search questions with relevant passages. Its raw score is roughly −11 to +11. It isn't a cosine and not a probability.

## How it's wired

`retrieve()`, `answer()` and `store.search()` take `rerank=True` (off by default). The reranker reads `section + text`. `Source.score` is still the cosine, used by the threshold; `Source.rerank_score` is new.

## Run

```bash
python steps/07_reranking/reranking.py    # about 1 min, no LLM calls; the first run downloads the model
```

## Data

`data/golden_hard.json`: 27 new questions (21 answerable, 6 that sound covered but aren't) where several chunks look right. They were written **before** the reranker was run, and live in their own file so the numbers of Steps 05 and 06 stay reproducible. With the 46 earlier questions: 73 in total, 59 answerable.

## Findings

### 1. Reranking helps every search method, and they end up equal

hit@1 (right chunk first), before → after reranking 20 candidates:

| | earlier dev (25) | earlier test (13) | hard dev (12) | hard test (9) | all (59) |
|---|---|---|---|---|---|
| dense | 0.64 → 0.92 | 0.85 → 1.00 | 0.92 → 1.00 | 0.78 → 0.89 | **0.76 → 0.95** |
| hybrid, RRF | 0.80 → 0.92 | 0.85 → 1.00 | 0.92 → 1.00 | 0.56 → 0.89 | **0.80 → 0.95** |
| hybrid, weighted | 0.88 → 0.92 | 0.92 → 1.00 | 0.92 → 1.00 | 0.67 → 0.89 | **0.86 → 0.95** |

- recall@3 becomes **1.00** for all three (from 0.93, 0.92 and 0.98).
- The three rows end up identical because all three have the right chunk among their candidates. Once they do, the reranker alone decides the order.
- **How sure?** Question by question, dense improved on 11 and got worse on 0 (p = 0.001), RRF 10 and 1 (p = 0.012), weighted 6 and 1 (p = 0.125). So for weighted hybrid, the gain is likely but not proven by this set.

### 2. Step 06's winner didn't hold up on new questions

On the hard test questions, weighted hybrid had recall@3 **0.89** and hit@1 0.67; plain dense had **1.00** and 0.78. The 0.25 weight was tuned on questions full of error codes, and these are mostly paraphrases. A reranker makes this matter much less: the search method only has to get the chunk into the top 20.

### 3. What moved (weighted hybrid)

| | Question | Rank |
|---|---|---|
| better | q12 If I quit, do I get money for time off I never took? | 2 → 1 |
| better | q13 Will the company pay for my visa? | 2 → 1 |
| better | q37 I keep getting error 6104, what is it? | 2 → 1 |
| better | h01 Do unused holidays disappear at some point? | 2 → 1 |
| better | h14 How far ahead must I ask for a three-week holiday? | 2 → 1 |
| better | h15 Can I claim a beer with dinner on a work trip? | 4 → 1 |
| **worse** | q40 How do I fix ERR-6201? | 1 → 2 |

Three questions still have a wrong #1: q07 ("holiday days" → *Public holidays*), q40, and h19 ("typed my password wrong" → password expired, instead of account locked).

### 4. Error codes: mostly solved, with one exception

Right code first, out of 28, before → after:

| Phrasing | dense | RRF | weighted |
|---|---|---|---|
| "ERR-6140" | 14 → 28 | 25 → 28 | 28 → 28 |
| "What does ERR-6140 mean?" | 12 → 28 | 22 → 28 | 28 → 28 |
| "I keep getting error 6140, what is it?" | 14 → 28 | 22 → 28 | 24 → 28 |
| **"How do I fix ERR-6140?"** | 12 → 24 | **26 → 24** | **28 → 24** |

Reading both texts together lets the model compare the code's pieces directly, which two separate vectors can't do. But for "How do I fix…" it sometimes prefers a similar code: ERR-6301 scored 3.41 against 3.33 for the right ERR-6201. Weighted hybrid, with BM25's exact match, had all 28 right before reranking.

### 5. Ten candidates were enough here

Dev, hit@1 / recall@3:

| Candidates | dense | RRF | weighted | Mac GPU | CPU |
|---|---|---|---|---|---|
| 5 | 0.86 / 0.92 | 0.95 / 1.00 | 0.95 / 1.00 | 10 ms | 17 ms |
| 10 | 0.95 / 1.00 | 0.95 / 1.00 | 0.95 / 1.00 | 13 ms | 24 ms |
| **20** | 0.95 / 1.00 | 0.95 / 1.00 | 0.95 / 1.00 | 24 ms | 55 ms |
| 50 | 0.95 / 1.00 | 0.95 / 1.00 | 0.95 / 1.00 | 49 ms | 125 ms |

Default: 20, a margin for a bigger collection (this one has only 52 chunks) at little cost next to an LLM call. With 5 candidates, dense had already lost evidence the reranker couldn't bring back.

### 6. The section header helps the reranker too

Dev, 20 candidates: section + text gives hit@1 0.95 and recall@3 1.00; text only gives 0.92 and 0.97.

### 7. The rerank score can't say "not in the documents"

How often does a random answerable question outscore a random unanswerable one (AUC; 0.5 is a coin flip)?

| Best score per question | vs related but not covered (11) | vs unrelated (3) |
|---|---|---|
| cosine | 0.69 | 1.00 |
| rerank | 0.67 | 1.00 |

- **Confidently wrong:** "What does ERR-6420 mean?" (no such code) scores **7.04**, higher than most real answers.
- **Right but very low:** "Can I claim a beer with dinner on a work trip?" scores **−10.39**, with the right chunk first (the next one is at −10.50). Another right answer is at −10.17.
- No cut-off works: `rerank >= -5` still lets 5 of 11 through and loses 26% of the evidence.

The model was trained to **order** passages for one question, not to give scores that mean the same across questions. So the threshold stays on the cosine, and the prompt's "I don't know" rule handles related questions.

### 8. The 0.3 threshold now drops an answer on a dev question

After reranking, recall@3 is 1.00, but the cosine threshold of 0.3 cuts it to 0.97. It drops q11 (cosine 0.295, known since Step 05) and now **h03** (0.288, "I had to work on Christmas Day. What do I get for it?").

h03 is a **dev** question, so this time tuning on it is allowed. At **0.25** no evidence is lost, 10 of 11 related questions get through instead of 9, and unrelated ones (0.08 at most) are still blocked. The default stays 0.3 so earlier steps don't change; Step 08 should use 0.25.

### Predictions, checked

| Prediction | Result |
|---|---|
| Fixes most of the four wrong #1s | ✅ 3 of 4 (not q07) |
| Helps paraphrases, may hurt bare codes | ❌ for bare codes: 28 / 28. But "How do I fix…" did get worse |
| RRF catches up with weighted fusion | ✅ and so does plain dense |
| 50 candidates cost time, add little accuracy | ✅ nothing gained after 10 |
| Score separates unrelated, not related-but-uncovered | ✅ AUC 1.00 and 0.67 |

### Decision

For Step 08's API: hybrid search, 20 candidates, rerank, top 3, cosine threshold 0.25. Hybrid stays although dense did equally well here: it needs fewer candidates (5 were enough), which should matter more as the collection grows.

**Caveats:** 59 questions over 52 chunks, all written by the same author as the documents. No LLM answers were run, so it isn't shown that better ranking gives better *answers*; the top 3 already held nearly all the evidence before.

## Files

- `rag/rerank.py`: `load_reranker()`, `rerank_scores()`, `rerank()`
- `rag/answer.py`, `rag/store.py`: the `rerank` option; `rag/chunking.py`: `Source.rerank_score`
- `rag/evaluation.py`: `rerank_rankings()`, `GOLDEN_HARD_PATH`
- `data/golden_hard.json`, `ui/step_07_reranking.py`
