"""Retrieval-augmented answers (Steps 02-06): retrieve chunks, build a prompt, generate."""

from dataclasses import dataclass

from rag import store
from rag.chunking import Chunk, Source
from rag.embeddings import search
from rag.hybrid import combine
from rag.keyword import BM25
from rag.llm import LLMResponse, generate

SYSTEM_PROMPT = """You answer questions about company policies using only the numbered \
passages provided. A passage may start with the document section it came from, in parentheses.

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
    sources: list[Source]  # chunks that were sent to the model
    prompt: str  # the exact user message the model saw ("" if the LLM was skipped)
    llm: LLMResponse | None  # None when nothing passed the threshold


def retrieve(
    question: str,
    chunks: list[Chunk],
    top_k: int = 3,
    threshold: float = 0.3,
    contextual_headers: bool = True,
    mode: str = "dense",
    fusion: str = "rrf",
    rrf_k: int = 60,
    keyword_weight: float | None = None,
) -> list[Source]:
    """Rank chunks for the question; keep the top k above the threshold.

    mode: "dense" (meaning, Steps 01-05), "keyword" (BM25) or "hybrid" (both merged,
    by "rrf" or "weighted" fusion; see rag/hybrid.py).
    With contextual_headers, each chunk is searched together with its section path
    ("Leave > Vacation\nUp to 5 days ..."), but the plain chunk is what we return.
    Source.score is always the cosine similarity, so one threshold works in every mode."""
    texts = [c.embedding_text if contextual_headers else c.text for c in chunks]
    dense = search(question, texts, top_k=len(texts))  # every chunk, best first
    similarity = {r.index: r.score for r in dense}  # r.index points back into `chunks`
    keyword = BM25(texts).rank(question) if mode != "dense" else []
    order = combine(mode, [(r.index, r.score) for r in dense], keyword, fusion, rrf_k, keyword_weight)
    return [Source(chunks[i], similarity[i]) for i in order[:top_k] if similarity[i] >= threshold]


def build_prompt(question: str, sources: list[Source]) -> str:
    """Number the passages so the model can cite them, then append the question."""
    passages = []
    for i, source in enumerate(sources, start=1):
        label = f"({source.chunk.section})\n" if source.chunk.section else ""
        passages.append(f"[{i}] {label}{source.chunk.text}")
    joined = "\n\n".join(passages)
    return f"<passages>\n{joined}\n</passages>\n\nQuestion: {question}"


def answer(
    question: str,
    chunks: list[Chunk] | None = None,
    top_k: int = 3,
    threshold: float = 0.3,
    contextual_headers: bool = True,
    mode: str = "dense",
    fusion: str = "rrf",
) -> RAGAnswer:
    """The full RAG loop: retrieve the best chunks, then ask the LLM.

    With a list of chunks, search them in memory (Steps 02-03). Without one, search
    the chunks stored in Postgres (Step 04), which were embedded at ingest time.
    mode and fusion pick the search method (Step 06)."""
    # 1) Retrieve.
    if chunks is None:
        sources = store.search(question, top_k, threshold, mode, fusion)
    else:
        sources = retrieve(question, chunks, top_k, threshold, contextual_headers, mode, fusion)

    # 2) Nothing relevant: answer "I don't know" without paying for an LLM call.
    if not sources:
        return RAGAnswer(question, NO_CONTEXT_ANSWER, [], "", None)

    # 3) Augment + generate.
    prompt = build_prompt(question, sources)
    reply = generate(SYSTEM_PROMPT, prompt)
    return RAGAnswer(question, reply.text, sources, prompt, reply)
