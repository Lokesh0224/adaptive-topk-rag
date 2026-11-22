import sys, pathlib, json, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src.retriever import BM25Retriever
from src.generator import Generator
from src.metrics import exact_match, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

data = json.load(open("data/processed/subset.json"))
ret = BM25Retriever(data)
gen = Generator(max_input_tokens=a.max_len)   # no cache: this is only a timing run

for k in (2, 5, 8):
    rows = []
    for q in data[: a.n]:
        docs = ret.rank(q["question"], k)
        rows.append((gen.answer(q["id"], q["question"], docs), q))
    lat = np.array([r["latency_ms"] for r, _ in rows])
    print(
        f"k={k} max_len={a.max_len}  latency mean={lat.mean():.0f}ms  "
        f"tokens_used={np.mean([r['tokens_used'] for r,_ in rows]):.0f}  "
        f"tokens_full={np.mean([r['tokens_full'] for r,_ in rows]):.0f}  "
        f"truncated={np.mean([r['truncated'] for r,_ in rows]):.0%}  "
        f"EM={np.mean([exact_match(r['answer'], q['answer']) for r,q in rows]):.2f}  "
        f"F1={np.mean([f1_score(r['answer'], q['answer']) for r,q in rows]):.2f}"
    )