# Step 01 — Embeddings and similarity

## The idea

An **embedding model** turns a piece of text into a list of numbers (a vector). Texts with similar meaning get vectors that point in similar directions.

**Cosine similarity** measures how closely two vectors point the same way: `1.0` = same direction, `~0` = unrelated.

**Retrieval** = embed the question with the same model, then rank stored passages by similarity to it. This is the "R" in RAG.

## Run

```bash
python steps/01_embeddings/embeddings.py
```

The first run downloads a small local model (`all-MiniLM-L6-v2`, ~90 MB). No API key needed.

## What to observe

1. **Meaning, not words** — "Do freelancers get medical cover?" should find the contractors / health insurance passage despite sharing almost no words.
2. **It always returns something** — "What is the capital of France?" still gets 3 results, just with low scores. Real systems need a minimum score threshold.
3. **Exact codes are a weak spot** — check how confidently `ERR-4012` ranks. This motivates keyword search in step 06.

## Try it yourself

- Add your own passages and questions.
- Ask the same question in very different words.
- Note the score ranges you see for "relevant" vs "unrelated".

## Findings

_(results and observations from running this step)_
