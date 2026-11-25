"""Shared cache-only experiment helpers. This module never imports the generator."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.router_v2 import ScoreCutoffRouter, HybridRouter

ROOT = Path(__file__).resolve().parents[1]
LABEL = "EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result"


def read_json(path):
    with open(ROOT / path) as f:
        return json.load(f)


def source_sha():
    return hashlib.sha256((ROOT / "src/router_v2.py").read_bytes()).hexdigest()


def frozen():
    obj = read_json("results/router_v2_frozen.json")
    if obj["source_sha256"] != source_sha():
        raise RuntimeError("router_v2.py differs from frozen SHA-256; aborting")
    return obj


def make_policy(params):
    cls = HybridRouter if params["family"] == "hybrid" else ScoreCutoffRouter
    kwargs = {k: params[k] for k in ["tau", "grid", "k_cap_comparison"] if k in params}
    return cls(**kwargs)


def cache_records():
    with open(ROOT / "results/cache.jsonl") as f:
        return {r["key"]: r for r in map(json.loads, f)}


def baseline_frame(path):
    df = pd.read_csv(ROOT / path, keep_default_na=False)
    if df.duplicated(["id", "k"]).any():
        raise RuntimeError(f"Duplicate (id,k) in {path}")
    return df.set_index(["id", "k"], drop=False)


def cached_rows(data, ranked, policy, baseline, cache):
    if len(data) != len(ranked):
        raise RuntimeError('Question/ranking length mismatch; refusing partial evaluation')
    rows = []
    for q, docs in zip(data, ranked):
        k = policy.choose(q["question"], docs)
        titles = [d["title"] for d in docs[:k]]
        key = q["id"] + "|" + "|".join(titles)
        pair = (q["id"], k)
        if pair not in baseline.index or key not in cache:
            raise RuntimeError(f"Missing stored answer: id={q['id']}, k={k}, titles={titles}; "
                               f"baseline_present={pair in baseline.index}; cache_present={key in cache}. No generation allowed.")
        row = baseline.loc[pair].to_dict()
        rec = cache[key]
        if row["pred"] != rec["answer"] or int(row["tokens_used"]) != rec["tokens_used"]:
            raise RuntimeError(f"Cache/baseline disagreement: id={q['id']}, k={k}, titles={titles}")
        row["selected_titles"] = json.dumps(titles)
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def mean_stats(df):
    return {"mean_k": float(df.k.mean()), "f1": float(df.f1.mean()),
            "em": float(df.em.mean()), "tokens": float(df.tokens_used.mean()),
            **{f"count_k{k}": int((df.k == k).sum()) for k in (1, 2, 3, 4, 5, 8)}}


def random_mix(base, target_tokens):
    """Expected k2/k8 per-question metric vectors at the same aggregate budget."""
    b2 = base.xs(2, level="k").sort_index()
    b8 = base.xs(8, level="k").loc[b2.index]
    fraction = (b8.tokens_used.mean() - target_tokens) / (b8.tokens_used.mean() - b2.tokens_used.mean())
    if not 0 <= fraction <= 1:
        return None, float(fraction)
    mix = b2[["f1", "em", "tokens_used"]] * fraction + b8[["f1", "em", "tokens_used"]] * (1 - fraction)
    return mix, float(fraction)


def frontier_f1(base, tokens):
    fixed = base.groupby(level="k")[["f1", "tokens_used"]].mean().sort_values("tokens_used")
    return float(np.interp(tokens, fixed.tokens_used, fixed.f1))


def write_json(path, obj, exclusive=False):
    with open(ROOT / path, "x" if exclusive else "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
