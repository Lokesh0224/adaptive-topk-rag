import sys, pathlib, json, time, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd, yaml
from tqdm import tqdm
from src.retriever import BM25Retriever
from src.generator import Generator
from src.metrics import exact_match, f1_score, retrieval_recall, all_gold_hit

cfg = yaml.safe_load(open("configs/default.yaml"))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=None, help="only evaluate the first n questions (smoke test)")
ap.add_argument("--ks", type=int, nargs="+", default=cfg["baseline_ks"])
ap.add_argument("--data", default=cfg["data"]["subset_path"])
ap.add_argument("--tag", default="")
a = ap.parse_args()

data = json.load(open(a.data))
ret = BM25Retriever(data)                      # always pool ALL 500 questions' paragraphs
qs = data[: a.n] if a.n else data

res = pathlib.Path("results"); res.mkdir(exist_ok=True)
kmax = max(a.ks)
ranked, ret_ms = {}, {}
for q in qs:
    t = time.perf_counter()
    ranked[q["id"]] = ret.rank(q["question"], kmax)   # top-k is a prefix of top-kmax
    ret_ms[q["id"]] = (time.perf_counter() - t) * 1000

g = cfg["generator"]
gen = Generator(model=g["model"], max_input_tokens=g["max_input_tokens"],
                max_new_tokens=g["max_new_tokens"], cache_path="results/cache.jsonl")

rows = []
for k in a.ks:
    for q in tqdm(qs, desc=f"k={k}"):
        docs = ranked[q["id"]][:k]
        r = gen.answer(q["id"], q["question"], docs)
        titles = [d["title"] for d in docs]
        seen = titles[: r["docs_seen"]]
        rows.append({
            "system": f"fixed_k{k}", "id": q["id"], "type": q["type"], "level": q["level"], "k": k,
            "pred": r["answer"], "gold": q["answer"],
            "em": exact_match(r["answer"], q["answer"]),
            "f1": f1_score(r["answer"], q["answer"]),
            "recall": retrieval_recall(titles, q["gold_titles"]),
            "all_gold": all_gold_hit(titles, q["gold_titles"]),
            "ctx_recall": retrieval_recall(seen, q["gold_titles"]),
            "ctx_all_gold": all_gold_hit(seen, q["gold_titles"]),
            "docs_seen": r["docs_seen"], "tokens_used": r["tokens_used"],
            "tokens_full": r["tokens_full"], "truncated": float(r["truncated"]),
            "gen_ms": r["latency_ms"], "ret_ms": ret_ms[q["id"]],
        })

df = pd.DataFrame(rows)
sfx = (f"_{a.tag}" if a.tag else "") + (f"_n{a.n}" if a.n else "")
df.to_csv(res / f"baseline_per_question{sfx}.csv", index=False)
summ = df.groupby("k").agg(
    EM=("em", "mean"), F1=("f1", "mean"), recall=("recall", "mean"),
    all_gold=("all_gold", "mean"), ctx_recall=("ctx_recall", "mean"),
    ctx_all_gold=("ctx_all_gold", "mean"), docs_seen=("docs_seen", "mean"),
    tokens=("tokens_used", "mean"), truncated=("truncated", "mean"),
    gen_ms=("gen_ms", "mean"),
).round(3)
summ.to_csv(res / f"baseline_summary{sfx}.csv")
print(summ.to_string())