"""Exploratory score-based routing; the frozen v1 implementation is unchanged."""
import math
from src.complexity import looks_comparison

GRID = (1, 2, 3, 4, 5, 8)


class ScoreCutoffRouter:
    name = "score_cutoff_v2"

    def __init__(self, tau, grid=GRID):
        self.tau = float(tau)
        self.grid = tuple(sorted(set(grid)))
        if not 0 <= self.tau <= 1 or not self.grid or self.grid[0] != 1:
            raise ValueError("tau must be in [0,1] and grid must start at 1")

    def choose(self, question, docs):
        if not docs or docs[0]["score"] <= 0:
            return 1
        n = sum(d["score"] >= self.tau * docs[0]["score"] for d in docs)
        return max(k for k in self.grid if k <= max(1, n))


class HybridRouter(ScoreCutoffRouter):
    name = "hybrid_v2"

    def __init__(self, tau, k_cap_comparison, grid=GRID):
        super().__init__(tau, grid)
        if k_cap_comparison not in self.grid:
            raise ValueError("comparison cap must be in grid")
        self.k_cap_comparison = k_cap_comparison

    def choose(self, question, docs):
        k = super().choose(question, docs)
        return min(k, self.k_cap_comparison) if looks_comparison(question) else k


def evidence_features(scores):
    """Question-only retrieval evidence features; larger top1 suggests coverage."""
    values = [float(s) for s in scores]
    if not all(math.isfinite(s) for s in values):
        raise ValueError("scores must be finite")
    s = (values + [0.0] * 8)[:8]
    mean = sum(s) / len(s)
    denom = s[0] if s[0] > 0 else 1.0
    return {"top1": s[0], "top2": s[1], "mean": mean,
            "std": math.sqrt(sum((x - mean) ** 2 for x in s) / len(s)),
            "gap12": (s[0] - s[1]) / denom,
            "ratio3": s[2] / denom, "ratio8": s[7] / denom}


def weak_evidence(scores, threshold):
    """A warning, not abstention or proof of absence; threshold is dev-fitted."""
    top1 = evidence_features(scores)["top1"]
    return bool(top1 <= 0 or top1 < threshold)
