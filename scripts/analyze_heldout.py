import numpy as np, pandas as pd

rng = np.random.default_rng(42)

def ci(d, idx):
    d = np.asarray(d, float)
    m = d[idx].mean(axis=1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

# ---- 1. latency: paired bootstrap, router minus fixed_k8 ----
raw = pd.read_csv("results/latency_raw.csv")
pq = raw.groupby(["system", "id"]).agg(ms=("total_ms", "median"), k=("k", "first")).reset_index()
piv = pq.pivot(index="id", columns="system", values="ms")
idx = rng.integers(0, len(piv), size=(10000, len(piv)))
print("== Latency (100 questions, median of repeats) ==")
for ref in ("fixed_k8", "fixed_k4"):
    d, lo, hi = ci(piv["router"] - piv[ref], idx)
    print(f"router minus {ref}: {d:+.0f} ms  [{lo:+.0f}, {hi:+.0f}]  ({d / piv[ref].mean():+.1%} of {ref} mean)")
routed = (pq[pq.system == "router"].k == 2).mean()
print(f"routed to k=2 in this sample: {routed:.1%}")

# ---- 2. held-out per-type check ----
b = pd.read_csv("results/baseline_per_question_heldout.csv")
print("\n== Held-out: fixed k=2 vs k=8 by gold type (analysis only) ==")
for t in ("comparison", "bridge"):
    f2 = b[(b.k == 2) & (b.type == t)].set_index("id").f1
    f8 = b[(b.k == 8) & (b.type == t)].set_index("id").f1.loc[f2.index]
    i2 = rng.integers(0, len(f2), size=(10000, len(f2)))
    d, lo, hi = ci(f2 - f8, i2)
    print(f"{t:10s} n={len(f2):3d}  F1(k=2)={f2.mean():.3f}  F1(k=8)={f8.mean():.3f}  "
          f"k2 minus k8: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# ---- 3. rule detector quality on held-out ----
p = pd.read_csv("results/proposed_per_question_heldout.csv")
p["says_comparison"] = p.k == 2
print("\nrule detector vs gold type (held-out):")
print(pd.crosstab(p.type, p.says_comparison, rownames=["gold"], colnames=["detector says comparison"]).to_string())