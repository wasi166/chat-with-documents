"""Splitting documents into chunks (Step 03).

Four strategies, from naive to structure-aware:
- fixed_size_chunks   cut every N characters (baseline; cuts mid-word)
- sentence_chunks     pack whole sentences, overlap by whole sentences
- recursive_chunks    paragraphs -> lines -> sentences -> words, biggest unit that fits
- split_markdown_sections + any of the above: never mix two sections in one chunk

chunk_document() ties them together and returns Chunk objects with metadata.
"""

import re
from dataclasses import dataclass

STRATEGIES = ["fixed", "sentence", "recursive"]


# --- Strategy 1: fixed-size -----------------------------------------------------


def fixed_size_chunks(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Cut every `size` characters; neighbouring chunks share `overlap` characters."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    # Stop early enough that the last chunk is not made only of overlap.
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), step)]


# --- Strategy 2: sentences --------------------------------------------------------

# The position right after . ! or ? followed by whitespace. The lookbehind (?<=...)
# keeps the punctuation on the sentence. Known limitation: "e.g. this" is split too.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def sentence_chunks(text: str, max_chars: int = 500, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of at most max_chars (a single longer
    sentence becomes its own chunk). The last N sentences repeat in the next chunk."""
    chunks: list[str] = []
    current: list[str] = []
    for sentence in split_sentences(text):
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            # current[-0:] would be the whole list (-0 == 0), hence the guard.
            current = current[-overlap_sentences:] if overlap_sentences else []
            # If the overlap alone leaves no room for the next sentence, drop it.
            while current and len(" ".join(current + [sentence])) > max_chars:
                current.pop(0)
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# --- Strategy 3: recursive --------------------------------------------------------

SEPARATORS = ["\n\n", "\n", ". ", " "]  # coarsest first


def recursive_chunks(text: str, max_chars: int = 500, separators: list[str] = SEPARATORS) -> list[str]:
    """Split on the coarsest separator, merge neighbouring pieces while they fit,
    and recurse with finer separators only on pieces that are too big alone."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    if not separators:  # nothing natural left to split on: cut characters
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    sep, finer = separators[0], separators[1:]
    chunks: list[str] = []
    current = ""
    for piece in text.split(sep):
        if not piece.strip():
            continue
        candidate = piece if not current else current + sep + piece
        if len(candidate) <= max_chars:
            current = candidate  # still fits: keep growing
            continue
        if current:
            chunks.append(current)  # full: close it
        if len(piece) > max_chars:
            chunks.extend(recursive_chunks(piece, max_chars, finer))  # too big alone: go finer
            current = ""
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def split_text(text: str, strategy: str, max_chars: int, overlap: int | None = None) -> list[str]:
    """Run one strategy. `overlap` means characters for "fixed" (default 20% of
    max_chars), sentences for "sentence" (default 1), and is ignored for "recursive"."""
    if strategy == "fixed":
        return fixed_size_chunks(text, max_chars, max_chars // 5 if overlap is None else overlap)
    if strategy == "sentence":
        return sentence_chunks(text, max_chars, 1 if overlap is None else overlap)
    if strategy == "recursive":
        return recursive_chunks(text, max_chars)
    raise ValueError(f"Unknown strategy {strategy!r}: use one of {STRATEGIES}")


# --- Strategy 4: structure-aware (markdown headings) ----------------------------

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")  # "### Parental leave" -> ("###", "Parental leave")


@dataclass
class Section:
    path: list[str]  # ["Employee Handbook", "Leave", "Parental leave"]
    text: str


def split_markdown_sections(markdown: str) -> list[Section]:
    """Split a markdown document at its headings. Each section knows its heading path."""
    sections: list[Section] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:  # a heading with nothing under it is not a section
            sections.append(Section(list(path), body))  # list(): a copy, not the live list
        lines.clear()

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match:
            flush()  # the previous section ends here
            level = len(match.group(1))  # "###" -> 3
            # Keep the parents, replace this level and everything below it.
            path[:] = path[: level - 1] + [match.group(2).strip()]
            continue
        lines.append(line)
    flush()  # the last section
    return sections


# --- Chunks with metadata ---------------------------------------------------------


@dataclass
class Chunk:
    text: str  # what the LLM sees and the user reads
    source: str  # "handbook.md"
    section: str  # "Employee Handbook > Leave > Vacation" ("" if unknown)
    index: int  # position in the document

    @property
    def embedding_text(self) -> str:
        """What gets embedded: the heading path + the text (a contextual header)."""
        return f"{self.section}\n{self.text}" if self.section else self.text


@dataclass
class Source:
    """A retrieved chunk and its similarity to the question."""

    chunk: Chunk
    score: float
    rerank_score: float | None = None  # set by rag/rerank.py (Step 07)


def chunk_document(
    markdown: str,
    source: str,
    strategy: str = "sentence",
    max_chars: int = 600,
    overlap: int | None = None,
    by_headings: bool = True,
) -> list[Chunk]:
    """Split a document into Chunk objects. With by_headings, split into sections
    first so no chunk mixes two sections; without it, the whole document is one section."""
    if by_headings:
        sections = split_markdown_sections(markdown)
    else:
        sections = [Section([], markdown)]

    chunks: list[Chunk] = []
    for section in sections:
        heading = " > ".join(section.path)
        for piece in split_text(section.text, strategy, max_chars, overlap):
            if piece.strip():
                chunks.append(Chunk(piece.strip(), source, heading, index=len(chunks)))
    return chunks


def chunks_from_lines(text: str, source: str = "passages") -> list[Chunk]:
    """One chunk per non-empty line, no section (how Steps 01-02 treated passages)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return [Chunk(line, source, "", index=i) for i, line in enumerate(lines)]
