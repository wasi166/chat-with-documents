"""
Step 2 — Retrieval-augmented answers: retrieve passages, then let an LLM answer from them.

Setup (once):
    pip install sentence-transformers anthropic python-dotenv
    cp .env.example .env
    # then in .env, either:
    #   LLM_BACKEND=claude-code               (uses your Claude subscription via `claude -p`)
    #   LLM_BACKEND=api + ANTHROPIC_API_KEY   (pay-per-token API)

Run (from the project root):
    python steps/02_rag_answers/rag_answers.py
"""

import json
import os
import subprocess
import tempfile

import anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

load_dotenv()  # puts LLM_BACKEND / ANTHROPIC_API_KEY from .env into the environment

BACKEND = os.environ.get("LLM_BACKEND", "api")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # same retriever as step 01

passages = [
    "Employees receive 16 weeks of paid parental leave after 6 months of service.",
    "Travel expenses must be submitted within 30 days with original receipts.",
    "Remote employees can claim up to $500 per year for home office equipment.",
    "Contractors are not eligible for company health insurance.",
    "Error code ERR-4012 means the VPN certificate has expired.",
    "Full-time employees accrue 20 days of paid vacation per calendar year.",
    "Unused vacation days can be carried over, up to a maximum of 5 days.",
    "Employees can work remotely up to 3 days per week with manager approval.",
    "Meal expenses during travel are reimbursed up to $75 per day.",
    "The notice period for resignation is 4 weeks for all permanent staff.",
]
passage_vectors = embedder.encode(passages, normalize_embeddings=True)

SYSTEM_PROMPT = """You answer questions about company policies using only the numbered \
passages provided.
- Use only facts stated in the passages. Do not use outside knowledge.
- After each claim, cite the passage it came from, like [1] or [2][3].
- If the passages do not contain the answer, say "I don't know based on the \
provided documents." and nothing else.
- Keep answers short: one to three sentences."""


def ask_llm(system: str, user: str) -> str:
    """One call to Claude: a system prompt (the rules) + one user message."""
    if BACKEND == "claude-code":
        # Claude Code in headless mode, billed to your subscription. No tools, our own
        # system prompt, JSON output. The API key is removed so the CLI can't use it.
        completed = subprocess.run(
            ["claude", "-p", "--model", "opus", "--system-prompt", system, "--tools", "",
             "--output-format", "json", "--no-session-persistence"],
            input=user, capture_output=True, text=True, timeout=180, cwd=tempfile.gettempdir(),
            env={k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"},
        )
        return json.loads(completed.stdout)["result"]

    response = anthropic.Anthropic().beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low"},  # easy task: think briefly
        betas=["server-side-fallback-2026-07-01"],  # if declined, retry on
        fallbacks="default",  # a fallback model inside the same call
    )
    return "".join(b.text for b in response.content if b.type == "text")


def retrieve(question: str, top_k: int = 3, threshold: float = 0.3) -> list[str]:
    """Step 01 again: rank passages by meaning, keep the best ones above a threshold."""
    question_vector = embedder.encode(question, normalize_embeddings=True)
    scores = util.cos_sim(question_vector, passage_vectors)[0].tolist()
    ranked = sorted(zip(passages, scores), key=lambda p: p[1], reverse=True)
    return [text for text, score in ranked[:top_k] if score >= threshold]


def rag_answer(question: str) -> None:
    # 1) Retrieve
    sources = retrieve(question)
    print(f"Q: {question}")
    if not sources:
        # Nothing relevant: don't call the LLM at all.
        print("A: I don't know based on the provided documents. (no passage passed the threshold)\n")
        return

    # 2) Augment: put the numbered passages and the question into one message.
    numbered = "\n".join(f"[{i}] {text}" for i, text in enumerate(sources, start=1))
    prompt = f"<passages>\n{numbered}\n</passages>\n\nQuestion: {question}"

    # 3) Generate
    print("Sources:")
    for i, text in enumerate(sources, start=1):
        print(f"   [{i}] {text}")
    print(f"A: {ask_llm(SYSTEM_PROMPT, prompt)}\n")


# --- Without retrieval: the model has never seen our documents ------------------
question = "How many weeks of parental leave do we get?"
print("=== LLM alone (no documents) ===")
print(f"Q: {question}")
print(f"A: {ask_llm('Answer in at most three sentences.', question)}\n")

# --- With retrieval: the same question, grounded in our passages ----------------
print("=== RAG (retrieve, then answer) ===")
rag_answer(question)
rag_answer("Do freelancers get medical cover?")
rag_answer("Can I keep my unused vacation days, and how many?")  # needs 2 passages
rag_answer("How many sick days do I get per year?")  # passes retrieval, but no answer in it
rag_answer("What is the capital of France?")  # unrelated: stopped by the threshold
