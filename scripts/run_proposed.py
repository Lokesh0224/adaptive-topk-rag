import sys, pathlib, json, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, yaml
from tqdm import tqdm
from src.retriever import BM25Retriever
from src.generator import Generator
from src.pipeline import AdaptiveRAG, RuleRouter
from src.metrics import exact_match, f1_score, retrieval_recall, all_gold_hit

cfg = yaml.safe_load(open("configs/default.yaml"))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=cfg["data"]["subset_path"])
ap.add_argument("--tag", default="")
a = ap.parse_args()
sfx = f"_{a.tag}" if a.tag else ""

data = json.load(open(a.data))
g = cfg["generator"]
gen = Generator(model=g["model"], max_input_tokens=g["max_input_tokens"],
                max_new_tokens=g["max_new_tokens"], cache_path="results/cache.jsonl")
rag = AdaptiveRAG(BM25Retriever(data), gen, RuleRouter())

rows = []
for q in tqdm(data):
    o = rag.run(q)
    seen = o["titles"][: o["docs_seen"]]
    rows.append({
        "system": "rule_router", "id": q["id"], "type": q["type"], "level": q["level"], "k": o["k"],
        "pred": o["answer"], "gold": q["answer"],
        "em": exact_match(o["answer"], q["answer"]), "f1": f1_score(o["answer"], q["answer"]),
        "recall": retrieval_recall(o["titles"], q["gold_titles"]),
        "all_gold": all_gold_hit(o["titles"], q["gold_titles"]),
        "ctx_recall": retrieval_recall(seen, q["gold_titles"]),
        "ctx_all_gold": all_gold_hit(seen, q["gold_titles"]),
        "docs_seen": o["docs_seen"], "tokens_used": o["tokens_used"],
        "tokens_full": o["tokens_full"], "truncated": float(o["truncated"]),
        "gen_ms": o["latency_ms"], "ret_ms": o["ret_ms"], "est_ms": o["est_ms"],
    })
prop = pd.DataFrame(rows).set_index("id")
prop.to_csv(f"results/proposed_per_question{sfx}.csv")

base = pd.read_csv(f"results/baseline_per_question{sfx}.csv")
rng = np.random.default_rng(42)
n = len(prop)
idx = rng.integers(0, n, size=(10000, n))        # paired bootstrap


def ci(d):
    d = np.asarray(d, float)
    m = d[idx].mean(axis=1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])


print(f"\nrule_router on {a.data}: routed to k=2: {(prop.k == 2).mean():.1%}")
print(f"  F1={prop.f1.mean():.3f}  EM={prop.em.mean():.3f}  tokens={prop.tokens_used.mean():.0f}  "
      f"ctx_recall={prop.ctx_recall.mean():.3f}  gen_ms={prop.gen_ms.mean():.0f}")
for k in (8, 5, 4):
    b = base[base.k == k].set_index("id").loc[prop.index]
    for m in ("f1", "em"):
        d, lo, hi = ci(prop[m] - b[m])
        print(f"  {m.upper()} router minus k={k}: {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    t_saved = 1 - prop.tokens_used.mean() / b.tokens_used.mean()
    print(f"  tokens vs k={k}: {t_saved:+.1%} saved")
print("\nF1 by gold type (analysis only):")
print(prop.groupby("type").f1.agg(["mean", "count"]).round(3).to_string())