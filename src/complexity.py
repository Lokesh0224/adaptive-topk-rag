import re
import numpy as np

# Comparison cues: used as features and for the rule-based detector.
STRICT = {"both", "same", "older", "younger", "either", "than", "taller", "newer"}
YESNO_START = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had"}


def _words(q):
    return re.findall(r"[a-z0-9']+", q.lower())


def text_features(q: str) -> dict:
    raw = re.findall(r"[A-Za-z0-9']+", q)
    low = _words(q)
    return {
        "n_words": len(raw),
        "n_caps": sum(1 for w in raw[1:] if w[0].isupper()),
        "n_commas": q.count(","),
        "has_or": float(" or " in f" {q.lower()} "),
        "n_compare": sum(w in STRICT for w in low),
        "yesno_start": float(bool(low) and low[0] in YESNO_START),
        "n_digits": sum(w.isdigit() for w in raw),
    }


def score_features(scores) -> dict:
    """scores: BM25 scores of the top-8 docs, best first."""
    s = list(scores) + [0.0] * (8 - len(scores))
    s1 = s[0] + 1e-9
    return {"top1": s[0], "gap12": (s[0] - s[1]) / s1,
            "r3": s[2] / s1, "r5": s[4] / s1, "r8": s[7] / s1}


def feature_dict(question: str, scores) -> dict:
    return {**text_features(question), **score_features(scores)}


def looks_comparison(q: str) -> bool:
    """Rule-based comparison detector (text only)."""
    low = _words(q)
    return bool(" or " in f" {q.lower()} " or (low and low[0] in YESNO_START)
                or any(w in STRICT for w in low))