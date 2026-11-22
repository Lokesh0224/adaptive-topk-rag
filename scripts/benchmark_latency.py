import sys, pathlib, json, argparse, random
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, yaml
from src.retriever import BM25Retriever
from src.generator import Generator
from src.pipeline import AdaptiveRAG, FixedK, RuleRouter

cfg = yaml.safe_load(open("configs/default.yaml"))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/heldout.json")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--repeats", type=int, default=3)
a = ap.parse_args()

data = json.load(open(a.data))
ret = BM25Retriever(data)                                  # pooled over all 500 questions
sample = random.Random(42).sample(data, a.n)
g = cfg["generator"]
gen = Generator(model=g["model"], max_input_tokens=g["max_input_tokens"],
                max_new_tokens=g["max_new_tokens"], cache_path=None)   # no cache: real timing

systems = {"fixed_k2": FixedK(2), "fixed_k4": FixedK(4), "fixed_k8": FixedK(8), "router": RuleRouter()}
rags = {n: AdaptiveRAG(ret, gen, p) for n, p in systems.items()}

rows = []
for rep in range(a.repeats):
    for q in sample:                                       # systems interleaved per question
        for name in rags:
            o = rags[name].run(q)
            rows.append({"rep": rep, "id": q["id"], "system": name, "k": o["k"],
                         "total_ms": o["ret_ms"] + o["est_ms"] + o["latency_ms"],
                         "gen_ms": o["latency_ms"], "tokens": o["tokens_used"]})
    print(f"repeat {rep + 1}/{a.repeats} done", flush=True)

df = pd.DataFrame(rows)
per_q = df.groupby(["system", "id"]).agg(total_ms=("total_ms", "median"),
                                         tokens=("tokens", "first")).reset_index()
out = per_q.groupby("system").agg(
    mean_ms=("total_ms", "mean"), p50_ms=("total_ms", "median"),
    p95_ms=("total_ms", lambda x: np.percentile(x, 95)), tokens=("tokens", "mean")).round(1)
print("\nEnd-to-end latency per question (median of repeats, batch size 1, CPU):")
print(out.to_string())
df.to_csv("results/latency_raw.csv", index=False)
out.to_csv("results/latency_summary.csv")