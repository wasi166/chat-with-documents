# Step 05 — Evaluation with a golden question set

## The idea

Looking at a few answers can't tell two good settings apart, and it won't notice when a change breaks something. A **golden set** (questions with known right answers) turns "looks better" into numbers, and shows *which half* failed:

| | Retrieval | Generation |
|---|---|---|
| Question | did we fetch the right text? | was the answer good, given that text? |
| Needs an LLM | no: free, repeatable | yes: slower, varies a little |
| Metrics | hit@k, recall@k, precision@k, MRR | correctness, faithfulness, abstention, citations |

## The golden set (`data/golden.json`)

30 questions: 6 direct, 6 paraphrase, 4 detail, 4 multi-fact, 4 exact code, 3 related but unanswerable, 3 unrelated.

- **Evidence phrases, not chunk IDs.** Chunk IDs change with every re-chunking; phrases don't, so one set scores every strategy. `load_golden()` fails if a phrase isn't in the document, because a typo would look like a retrieval failure.
- **dev (20) and test (10).** Tune on dev only. Scores on questions you tuned on are too optimistic.

## Retrieval metrics

A question needs facts A and B; the top 3 is `noise, has A, noise`:

| Metric | Meaning | Value |
|---|---|---|
| hit@3 | any evidence found | 1 |
| recall@3 | share of the evidence found | 1/2 |
| precision@3 | share of useful chunks | 1/3 |
| reciprocal rank | 1 / rank of the first useful chunk | 1/2 |

MRR is the mean reciprocal rank. **Recall matters most for RAG**: the LLM can ignore noise, but can't use a fact it never saw. Precision@3 looks low here by design: with one useful chunk per question, the best possible is 0.33 (a little more when overlap repeats the evidence).

nDCG (rewards order, allows graded relevance) isn't built: our labels are yes/no.

## Answer metrics

| Metric | Checked by |
|---|---|
| abstention, "nothing else added" | code |
| citations exist; a cited chunk has the evidence | code |
| correctness against the reference | LLM judge |
| faithfulness to the passages | LLM judge |

- **Code wherever code can decide.** It's free and gives the same result every time.
- **The judge answers yes/no with written criteria**, not a 1–10 score. A verdict that can't be parsed is a *judge error*, never a silent pass or fail. A failed LLM call is an *error*, not a wrong answer.
- **Limits:** the same model writes and grades, and judges can favour their own style or long answers. Check a sample by hand.

Failures are labelled: **retrieval** (evidence not in the top k), **threshold** (it was, but scored too low and was dropped), **generation** (the LLM had it and still got it wrong).

## Run

```bash
python steps/05_evaluation/evaluate.py             # retrieval only, free, about 10 s
python steps/05_evaluation/evaluate.py --answers   # + answers and judge, about 2.5 min, up to ~54 LLM calls
python steps/05_evaluation/evaluate.py --saved     # reprint the last answer run, free
```

It uses handbook chunks in memory, so other documents in the database can't change the results. Answer runs are saved in `results/` (git-ignored).

## Findings

Run on 2026-12-02. Answers and judge: `claude-code` backend, Opus 4.5 (CLI 2.1.12). One run: 25 answer calls and 23 judge calls, plus 4 for the judge check.

**Retrieval on dev, k = 3 (recall / MRR):**

| Size | fixed | sentence | recursive | sentence + headings | recursive + headings |
|---|---|---|---|---|---|
| 150 | 0.81 / 0.88 | 0.78 / 0.77 | 0.84 / 0.81 | 0.94 / 0.90 | 0.94 / 0.91 |
| 300 | 1.00 / 0.89 | 0.88 / 0.81 | 1.00 / 0.91 | **1.00 / 0.93** | 1.00 / 0.94 |
| 600 | 1.00 / 0.97 | 1.00 / 0.94 | 1.00 / 0.88 | 1.00 / 0.93 | 1.00 / 0.93 |

**Current settings (sentence + headings, 300):** recall 0.84 at k=1 and 1.00 at k=3, 5 and 10. Precision falls from 0.88 (k=1) to 0.35, 0.21 and 0.11. On the test questions at k=3: recall 1.00, MRR 1.00. Without contextual headers dev recall drops to 0.94; the one question that flips is q07 ("holiday days").

**Threshold sweep on dev, k = 3:**

| Threshold | Recall | Related let through | Unrelated let through |
|---|---|---|---|
| 0.0 | 1.00 | 1.00 | 1.00 |
| 0.1–0.2 | 1.00 | 1.00 | 0.00 |
| 0.3 (current) | 1.00 | 0.50 | 0.00 |
| 0.4 | 0.84 | 0.50 | 0.00 |
| 0.5 | 0.62 | 0.00 | 0.00 |

**Answers (all 30):**

| Metric | Result | 95% interval |
|---|---|---|
| correct (answerable) | 23/24 | 80–99% |
| faithful (judged answers) | 23/23 | 86–100% |
| abstained (unanswerable) | 6/6 | 61–100% |
| abstained with nothing else added | 5/6 | 44–97% |
| wrongly abstained (answerable) | 1/24 | 1–20% |
| has a citation / all exist / cites the evidence | 23/23 each | 86–100% |

Observations, compared with the predictions:

1. **The only wrong answer came from the threshold, not from search or the LLM.** q11 ("Can I sit in a better cabin on a long flight?") ranked the right chunk **#1**, but at 0.295, just under 0.3. The LLM was never called. Retrieval metrics without the threshold said 1.00, so **measure the whole pipeline, not only the ranking**.
2. **I did not lower the threshold.** q11 is a *test* question, and dev gives no reason to change it (recall is 1.00 at both 0.2 and 0.3). Changing it because of q11 would be tuning on the test set. The honest next step is more borderline questions in dev. Three questions sit at 0.295–0.33, so 0.3 is fragile.
3. **No threshold separates related unanswerable questions cleanly** (prediction held). At 0.5 they are all blocked, but dev recall falls to 0.62. The prompt rule handled the two that reached the LLM (q26 and q27).
4. **"Nothing else" was not fully obeyed.** For "How many sick days?" the model said "I don't know…" and then explained what the passages do cover. Harmless here, but code that compares for exact equality would miss it.
5. **Plain sentence chunking at 300 was again the worst at that size** (prediction held): it missed q07 (holiday) and q13 (the visa bullet). This confirms Step 03 with a second question set that reuses some of its questions.
6. **"recall@5 beats recall@3 on multi-fact questions" did not hold:** both are 1.00. Only precision changed, so k=5 would just add noise here.
7. **Exact codes did fine** (prediction held), but one section holds all the codes, so this is not evidence for a large collection. "ERR-5003", which isn't in the handbook, still scored 0.335 on the VPN section and reached the LLM, which abstained.
8. **The judge looks usable, with a caveat.** I read all 23 judged answers and agreed with every verdict. Because all of them were right, I also gave it 4 deliberately bad answers, and it marked every one as bad. On one (q03: right amount plus a contradicted extra claim) it said *incorrect and unfaithful* where I expected *correct but unfaithful*. So the line between the two labels is blurry.
9. **The golden set is now too easy.** Recall is 1.00 for 9 of the 10 settings at 300 and 600 characters. It can catch regressions but can't rank good settings. Intervals are wide (23/24 means 80–99%), so small differences mean nothing. A larger document collection with similar sections is needed before Steps 06–07 can show a gain.

## Limits

- I wrote both the handbook and the questions, so they suit each other better than real ones would.
- Each question was answered once; LLM output varies between runs.
- The same model answers and judges.
