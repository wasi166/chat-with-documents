"""Retrieval-augmented answers (Steps 02-04): retrieve chunks, build a prompt, generate."""

from dataclasses import dataclass

from rag import store
from rag.chunking import Chunk, Source
from rag.embeddings import search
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
) -> list[Source]:
    """Rank chunks by similarity to the question; keep the top k above the threshold.

    With contextual_headers, each chunk is embedded together with its section path
    ("Leave > Vacation\\nUp to 5 days ..."), but the plain chunk is what we return."""
    texts = [c.embedding_text if contextual_headers else c.text for c in chunks]
    results = search(question, texts, top_k=top_k)
    # r.index points back into `chunks`, so we get the Chunk with its metadata.
    return [Source(chunks[r.index], r.score) for r in results if r.score >= threshold]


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
) -> RAGAnswer:
    """The full RAG loop: retrieve the best chunks, then ask the LLM.

    With a list of chunks, search them in memory (Steps 02-03). Without one, search
    the chunks stored in Postgres (Step 04), which were embedded at ingest time."""
    # 1) Retrieve.
    if chunks is None:
        sources = store.search(question, top_k, threshold)
    else:
        sources = retrieve(question, chunks, top_k, threshold, contextual_headers)

    # 2) Nothing relevant: answer "I don't know" without paying for an LLM call.
    if not sources:
        return RAGAnswer(question, NO_CONTEXT_ANSWER, [], "", None)

    # 3) Augment + generate.
    prompt = build_prompt(question, sources)
    reply = generate(SYSTEM_PROMPT, prompt)
    return RAGAnswer(question, reply.text, sources, prompt, reply)
