"""
Step 1 — Embeddings and similarity search (no LLM, no database).

Setup (once):
    pip install sentence-transformers

Run:
    python step1_embeddings.py
"""

from sentence_transformers import SentenceTransformer, util

# A small local embedding model (~90 MB, downloads on first run, no API key needed).
model = SentenceTransformer("all-MiniLM-L6-v2")

# Pretend these are passages from your company documents.
passages = [
    "Employees receive 16 weeks of paid parental leave after 6 months of service.",
    "The office Wi-Fi password is rotated on the first Monday of every month.",
    "Travel expenses must be submitted within 30 days with original receipts.",
    "Remote employees can claim up to $500 per year for home office equipment.",
    "Annual performance reviews take place every December.",
    "Contractors are not eligible for company health insurance.",
    "Error code ERR-4012 means the VPN certificate has expired.",
]

# 1) Embed every passage once. Each becomes a vector of 384 numbers.
passage_vectors = model.encode(passages, normalize_embeddings=True)
print(f"Each passage is now a vector of {passage_vectors.shape[1]} numbers.\n")


def search(question: str, top_k: int = 3) -> None:
    # 2) Embed the question with the SAME model.
    question_vector = model.encode(question, normalize_embeddings=True)

    # 3) Cosine similarity between the question and every passage.
    scores = util.cos_sim(question_vector, passage_vectors)[0]

    # 4) Rank passages by score, highest first.
    ranked = sorted(zip(passages, scores.tolist()), key=lambda p: p[1], reverse=True)

    print(f"Q: {question}")
    for text, score in ranked[:top_k]:
        print(f"   {score:.3f}  {text}")
    print()


# Notice: most of these questions share almost no words with the right passage.
search("How much time off do new parents get?")
search("Can I expense a desk for working from home?")
search("Do freelancers get medical cover?")
search("What does ERR-4012 mean?")
search("What is the capital of France?")  # nothing relevant — look at the scores
