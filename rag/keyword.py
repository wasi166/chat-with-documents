"""Keyword search with BM25 (Step 06): match the question's words, not its meaning.

BM25 scores a chunk by adding up, for every question word it contains:
    rarity (IDF)  x  mentions, levelled off (k1)  x  a bonus for short chunks (b)
"""

import math
import re
from collections import Counter

import numpy as np

# Words that appear in almost every question and say nothing about the topic.
STOPWORDS = set(
    """a about after all also am an and any are as at be been before being but by can could
    did do does doing don for from get gets got had has have how i if in into is it its me
    my no not of on or our should so than that the their them then there these they this
    to up us was we were what when where which who why will with would you your""".split()
)

# Lower-case words and numbers; a hyphen inside keeps the parts together ("err-4031", "wi-fi").
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def stem(word: str) -> str:
    """A tiny plural stemmer: flights -> flight, policies -> policy, boxes -> box.
    Real systems use Porter/Snowball stemming; this keeps the idea visible."""
    if len(word) <= 3 or any(ch.isdigit() for ch in word) or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def tokenize(text: str, stopwords: bool = True, stemming: bool = True, code_parts: bool = True) -> list[str]:
    """Text -> the words BM25 counts. Each option can be turned off to see what it does.

    code_parts: "err-4031" is kept whole AND split into "err" and "4031",
    so "error 4031" still matches it."""
    words = []
    for word in TOKEN.findall(text.lower()):
        pieces = [word]
        if code_parts and "-" in word:
            pieces += word.split("-")
        for piece in pieces:
            if stopwords and piece in STOPWORDS:
                continue
            words.append(stem(piece) if stemming else piece)
    return words


class BM25:
    """Count every chunk's words once; then score any question against all chunks."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75, **token_options):
        self.k1, self.b, self.token_options = k1, b, token_options
        self.counts = [Counter(tokenize(t, **token_options)) for t in texts]  # word -> mentions
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=float)
        self.avg_length = self.lengths.mean()
        n = len(texts)
        chunks_with = Counter(word for c in self.counts for word in c)  # document frequency
        # Rare words weigh more. The "1 +" keeps the weight positive even for common words.
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in chunks_with.items()}

    def question_words(self, question: str) -> list[str]:
        return list(dict.fromkeys(tokenize(question, **self.token_options)))  # unique, in order

    def contributions(self, question: str, i: int) -> dict[str, float]:
        """How much each question word adds to chunk i's score (the UI shows this)."""
        counts, length = self.counts[i], self.lengths[i]
        length_factor = 1 - self.b + self.b * length / self.avg_length  # >1 for long chunks
        out = {}
        for word in self.question_words(question):
            tf = counts.get(word, 0)
            if tf:
                out[word] = self.idf[word] * tf * (self.k1 + 1) / (tf + self.k1 * length_factor)
        return out

    def scores(self, question: str) -> np.ndarray:
        return np.array([sum(self.contributions(question, i).values()) for i in range(len(self.counts))])

    def rank(self, question: str) -> list[tuple[int, float]]:
        """(chunk index, score) for chunks sharing at least one word, best first."""
        scores = self.scores(question)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
