from src.metrics import normalize_answer, exact_match, f1_score, retrieval_recall, all_gold_hit
from src.retriever import BM25Retriever


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"


def test_em():
    assert exact_match("the Paris.", "Paris") == 1.0
    assert exact_match("Lyon", "Paris") == 0.0


def test_f1_partial():
    assert abs(f1_score("Barack Obama", "Obama") - 2 / 3) < 1e-9


def test_f1_yes_no_no_partial_credit():
    assert f1_score("yes", "no") == 0.0
    assert f1_score("yes", "yes") == 1.0


def test_recall():
    assert retrieval_recall(["A", "C"], ["A", "B"]) == 0.5
    assert all_gold_hit(["A", "B", "C"], ["A", "B"]) == 1.0
    assert all_gold_hit(["A"], ["A", "B"]) == 0.0


def test_retriever_finds_gold():
    qs = [{"paragraphs": [
        {"title": "Paris", "text": "Paris is the capital of France."},
        {"title": "Berlin", "text": "Berlin is the capital of Germany."},
        {"title": "Cats", "text": "Cats are small domestic animals."},
    ]}]
    r = BM25Retriever(qs)
    top = r.rank("capital of France", 1)
    assert top[0]["title"] == "Paris"