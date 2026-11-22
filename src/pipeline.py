import time
from src.complexity import looks_comparison


class FixedK:
    def __init__(self, k):
        self.k, self.name = k, f"fixed_k{k}"

    def choose(self, question, docs):
        return self.k


class RuleRouter:
    """Proposed system: comparison-like questions get a small k, the rest a large k."""
    name = "rule_router"

    def __init__(self, k_simple=2, k_complex=8):
        self.k_simple, self.k_complex = k_simple, k_complex

    def choose(self, question, docs):
        return self.k_simple if looks_comparison(question) else self.k_complex


class AdaptiveRAG:
    def __init__(self, retriever, generator, policy, kmax=8):
        self.ret, self.gen, self.policy, self.kmax = retriever, generator, policy, kmax

    def run(self, q):
        t0 = time.perf_counter()
        ranked = self.ret.rank(q["question"], self.kmax)
        t1 = time.perf_counter()
        k = self.policy.choose(q["question"], ranked)
        t2 = time.perf_counter()
        docs = ranked[:k]
        r = self.gen.answer(q["id"], q["question"], docs)
        return {**r, "k": k, "titles": [d["title"] for d in docs],
                "ret_ms": (t1 - t0) * 1000, "est_ms": (t2 - t1) * 1000}