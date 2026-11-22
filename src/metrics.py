import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    # Official HotpotQA rule: yes/no/noanswer must match exactly, no partial credit.
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    p_tok, g_tok = p.split(), g.split()
    common = Counter(p_tok) & Counter(g_tok)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(p_tok)
    recall = n_same / len(g_tok)
    return 2 * precision * recall / (precision + recall)


def retrieval_recall(retrieved_titles, gold_titles) -> float:
    """Fraction of gold supporting titles present in the retrieved set."""
    gold = set(gold_titles)
    if not gold:
        return 1.0
    return len(gold & set(retrieved_titles)) / len(gold)


def all_gold_hit(retrieved_titles, gold_titles) -> float:
    """1.0 only if every gold title was retrieved (needed for multi-hop answers)."""
    return float(set(gold_titles) <= set(retrieved_titles))