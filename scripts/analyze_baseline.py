import numpy as np, pandas as pd

df = pd.read_csv("results/baseline_per_question.csv")
F = df.pivot(index="id", columns="k", values="f1")
T = df.pivot(index="id", columns="k", values="tokens_used")
meta = df.drop_duplicates("id").set_index("id")[["type", "level"]].loc[F.index]
ks, n = list(F.columns), len(F)

rng = np.random.default_rng(42)
idx = rng.integers(0, n, size=(10000, n))          # paired bootstrap resamples

def boot(d):
    d = np.asarray(d, float)
    m = d[idx].mean(axis=1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

print("== Fixed-k F1 difference vs k=8 (paired bootstrap, 95% CI) ==")
for k in ks[:-1]:
    mean, lo, hi = boot(F[k] - F[8])
    flag = "" if lo <= 0 <= hi else "  <- significant"
    print(f"k={k} minus k=8: {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]{flag}")

print("\n== F1 by question type ==")
print(F.groupby(meta["type"]).mean().round(3).to_string())
print(meta["type"].value_counts().to_string())

# Oracle: smallest k that achieves each question's best F1 over the grid.
best = F.max(axis=1)
oracle_k = F.ge(best, axis=0).idxmax(axis=1)        # first (smallest) k hitting the max
col = F.columns.get_indexer(oracle_k)
o_tok = T.to_numpy()[np.arange(n), col]

print("\n== Oracle-k (upper bound, uses gold answers) ==")
print(f"oracle F1 = {best.mean():.3f}   mean tokens = {o_tok.mean():.0f}")
print("oracle k distribution:")
print(oracle_k.value_counts().sort_index().to_string())
print(f"questions with F1=0 at every k: {(best == 0).mean():.1%}")
print(f"questions where k=8 is worse than the best k: {(F[8] < best).mean():.1%}")
print(f"questions where k=2 already reaches the best F1: {(F[2] >= best).mean():.1%}")

print("\n== Fixed-k frontier for comparison ==")
for k in ks:
    print(f"k={k}: F1={F[k].mean():.3f}  tokens={T[k].mean():.0f}")

out = pd.DataFrame({"oracle_k": oracle_k, "best_f1": best, "type": meta["type"]})
out.to_csv("results/oracle_labels.csv")