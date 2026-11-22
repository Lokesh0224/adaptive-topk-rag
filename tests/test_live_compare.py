"""No model loading: exercise real pipelines with fake retrieval/generation."""
import time

import pytest

from scripts.live_compare import SAME_K, compare, difference_message, measure, render
from src.pipeline import AdaptiveRAG, FixedK, RuleRouter


class FakeRet:
    def rank(self, question, k):
        return [{"title": f"T{i}", "text": "text", "score": float(k-i)} for i in range(k)]


class FakeGen:
    def __init__(self):
        self.cache = {"stale": "must be removed"}
        self.calls = []

    def answer(self, qid, question, docs):
        assert not self.cache
        self.calls.append((qid, len(docs)))
        start = time.perf_counter()
        end = time.perf_counter()
        self.cache[qid] = "answer"
        return {"answer": "answer", "latency_ms": (end-start)*1000,
                "tokens_used": 10*len(docs), "docs_seen": len(docs)}


def pipelines():
    ret, gen = FakeRet(), FakeGen()
    return AdaptiveRAG(ret, gen, FixedK(8)), AdaptiveRAG(ret, gen, RuleRouter())


@pytest.mark.parametrize("scale", [1, 2])
def test_measure_uses_clock_and_pipeline_stage_values(monkeypatch, scale):
    ticks = iter(scale*t for t in [0, .001, .003, .004, .005, .012, .014])
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks))
    a, _ = pipelines()
    result = measure(a, "Who wrote this?")
    assert result["ret_ms"] == pytest.approx(scale*2)
    assert result["est_ms"] == pytest.approx(scale*1)
    assert result["gen_ms"] == pytest.approx(scale*7)
    assert result["total_ms"] == pytest.approx(scale*14)


def test_interleaved_fresh_calls_with_unique_ids():
    a, b = pipelines()
    rows = compare(a, b, "Are both authors?", 3)
    assert [k for _, k in a.gen.calls] == [8, 2, 8, 2, 8, 2]
    assert len({qid for qid, _ in a.gen.calls}) == 6
    assert all(len(records) == 3 for records in rows.values())


def records(times, k):
    return [{"total_ms": t, "k": k, "tokens_used": k*10} for t in times]


def test_same_k_message_even_with_large_timing_gap():
    message = difference_message(records([100, 101, 102], 8), records([20, 21, 22], 8))
    assert SAME_K in message
    assert "No routing speedup claimed" in message


def test_same_k_rendered():
    a, b = pipelines()
    output = render("Who wrote this?", compare(a, b, "Who wrote this?", 1))
    assert SAME_K in output
    assert "answers match" in output


@pytest.mark.parametrize("proposed,expected", [
    ([80, 99, 110], "within noise"),
    ([80, 90, 100], "within noise"),  # gap equals spread, must strictly exceed
    ([50, 51, 52], "faster"),
    ([150, 151, 152], "slower"),
])
def test_spread_threshold(proposed, expected):
    output = difference_message(records([100, 101, 102], 8), records(proposed, 2))
    assert expected in output


def test_warns_if_repeated_answers_change():
    a, b = pipelines()
    rows = compare(a, b, "Are both authors?", 2)
    rows["proposed"][1]["answer"] = "different"
    output = render("Are both authors?", rows)
    assert "WARNING: proposed answers differ across repeats" in output
    assert "answers differ" in output


def test_rejects_nonpositive_repeats():
    a, b = pipelines()
    with pytest.raises(ValueError, match="at least 1"):
        compare(a, b, "question", 0)
