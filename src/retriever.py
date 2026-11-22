import re
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "is", "was",
    "are", "were", "for", "by", "with", "as", "from", "that", "this", "it",
    "which", "who", "what", "when", "where", "did", "does", "do", "has", "have",
}


def tokenize(text: str):
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    """BM25 over a pooled corpus of paragraphs (title + text).

    Pooling the paragraphs of all questions makes retrieval non-trivial:
    each question competes against ~5,000 paragraphs, not just its own 10.
    """

    def __init__(self, questions):
        seen, self.docs = set(), []
        for q in questions:
            for p in q["paragraphs"]:
                key = (p["title"], p["text"])
                if key not in seen:
                    seen.add(key)
                    self.docs.append({"title": p["title"], "text": p["text"]})
        self.bm25 = BM25Okapi([tokenize(d["title"] + " " + d["text"]) for d in self.docs])

    def rank(self, question: str, k: int):
        """Return the top-k docs as dicts with a 'score', best first."""
        scores = self.bm25.get_scores(tokenize(question))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in top]