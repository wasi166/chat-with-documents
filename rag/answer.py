"""Retrieval-augmented answers (Step 02): retrieve, build a prompt, generate."""

from dataclasses import dataclass

from rag.embeddings import SearchResult, search
from rag.llm import LLMResponse, generate

SYSTEM_PROMPT = """You answer questions about company policies using only the numbered \
passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each claim, cite the passage it came from, like [1] or [2][3].
- If the passages do not contain the answer, say "I don't know based on the \
provided documents." and nothing else.
- Keep answers short: one to three sentences."""

NO_CONTEXT_ANSWER = "I don't know based on the provided documents."


@dataclass
class RAGAnswer:
    question: str
    text: str
    sources: list[SearchResult]  # passages that were sent to the model
    prompt: str  # the exact user message the model saw ("" if the LLM was skipped)
    llm: LLMResponse | None  # None when nothing passed the threshold


def build_prompt(question: str, sources: list[SearchResult]) -> str:
    """Number the passages so the model can cite them, then append the question."""
    passages = "\n".join(f"[{i}] {s.text}" for i, s in enumerate(sources, start=1))
    return f"<passages>\n{passages}\n</passages>\n\nQuestion: {question}"


def answer(
    question: str,
    passages: list[str],
    top_k: int = 3,
    threshold: float = 0.3,
) -> RAGAnswer:
    """The full RAG loop: retrieve the best passages, then ask the LLM."""
    # 1) Retrieve: rank passages by meaning, keep the top k above the threshold.
    results = search(question, passages, top_k=top_k)
    sources = [r for r in results if r.score >= threshold]

    # 2) Nothing relevant: answer "I don't know" without paying for an LLM call.
    if not sources:
        return RAGAnswer(question, NO_CONTEXT_ANSWER, [], "", None)

    # 3) Augment + generate.
    prompt = build_prompt(question, sources)
    reply = generate(SYSTEM_PROMPT, prompt)
    return RAGAnswer(question, reply.text, sources, prompt, reply)
