from src.complexity import looks_comparison
from src.pipeline import AdaptiveRAG, RuleRouter
from src.retriever import BM25Retriever


class FakeRet:
    def rank(self, q, k):
        return [{"title": f"T{i}", "text": "x", "score": 10.0 - i} for i in range(k)]


class FakeGen:
    def answer(self, qid, q, docs):
        n = len(docs)
        return {"key": qid, "qid": qid, "k": n, "answer": "a", "latency_ms": 1.0,
                "tokens_used": 10 * n, "tokens_full": 10 * n, "truncated": False,
                "docs_seen": n}


def test_comparison_rule():
    assert looks_comparison("Which is older, Tom Hanks or Brad Pitt?")
    assert looks_comparison("Are both X and Y American?")
    assert not looks_comparison("Who directed the film starring Tom Hanks?")


def test_router_picks_k():
    rag = AdaptiveRAG(FakeRet(), FakeGen(), RuleRouter())
    a = rag.run({"id": "1", "question": "Are both A and B poets?"})
    b = rag.run({"id": "2", "question": "Who wrote the book that inspired the film?"})
    assert a["k"] == 2 and a["titles"] == ["T0", "T1"]
    assert b["k"] == 8


def test_topk_is_prefix_of_larger_k():
    qs = [{"paragraphs": [{"title": f"D{i}", "text": f"topic{i} filler word{i}"} for i in range(12)]}]
    r = BM25Retriever(qs)
    full = [d["title"] for d in r.rank("topic3 topic7 filler", 8)]
    assert [d["title"] for d in r.rank("topic3 topic7 filler", 2)] == full[:2]