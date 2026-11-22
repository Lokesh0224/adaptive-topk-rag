import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.retriever import BM25Retriever
from src.complexity import feature_dict, looks_comparison


def load(path, sfx):
    data = json.load(open(path))
    ret = BM25Retriever(data)
    ids, feats = [], []
    for q in data:
        docs = ret.rank(q["question"], 8)
        feats.append(feature_dict(q["question"], [d["score"] for d in docs]))
        ids.append(q["id"])
    X = pd.DataFrame(feats, index=ids)
    df = pd.read_csv(f"results/baseline_per_question{sfx}.csv")
    F = df.pivot(index="id", columns="k", values="f1").loc[ids]
    T = df.pivot(index="id", columns="k", values="tokens_used").loc[ids]
    return data, X, F, T


dev, Xd, Fd, Td = load("data/processed/subset.json", "")
held, Xh, Fh, Th = load("data/processed/heldout.json", "_heldout")

# learned estimator: trained on dev only, evaluated on held-out only
yd = (Fd[2] >= Fd[8]).astype(int)
yh = (Fh[2] >= Fh[8]).astype(int)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
m.fit(Xd, yd)
p = m.predict_proba(Xh)[:, 1]
print(f"learned estimator AUC on held-out: {roc_auc_score(yh, p):.3f}")

n = len(held)
rule2 = np.array([looks_comparison(q["question"]) for q in held])
frac = rule2.mean()
n2 = int(round(frac * n))
learned2 = np.zeros(n, bool)
learned2[np.argsort(-p)[:n2]] = True              # same share routed to k=2 as the rule


def evaluate(route2):
    f1 = np.where(route2, Fh[2], Fh[8])
    tok = np.where(route2, Th[2], Th[8])
    return f1, tok


f_rule, t_rule = evaluate(rule2)
f_lrn, t_lrn = evaluate(learned2)
rand_f1 = frac * Fh[2].mean() + (1 - frac) * Fh[8].mean()
rand_tok = frac * Th[2].mean() + (1 - frac) * Th[8].mean()

print(f"\nshare routed to k=2: {frac:.1%} for both policies")
print(f"fixed k=8            F1={Fh[8].mean():.3f}  tokens={Th[8].mean():.0f}")
print(f"random routing       F1={rand_f1:.3f}  tokens={rand_tok:.0f}   (expected value)")
print(f"learned estimator    F1={f_lrn.mean():.3f}  tokens={t_lrn.mean():.0f}")
print(f"rule router          F1={f_rule.mean():.3f}  tokens={t_rule.mean():.0f}")

rng = np.random.default_rng(42)
idx = rng.integers(0, n, size=(10000, n))
d = f_rule - f_lrn
bm = d[idx].mean(axis=1)
print(f"rule minus learned F1: {d.mean():+.3f}  [{np.percentile(bm, 2.5):+.3f}, {np.percentile(bm, 97.5):+.3f}]")

# error analysis of the rule on held-out (gold type used for analysis only)
gold_comp = np.array([q["type"] == "comparison" for q in held])
for label, mask in (("FALSE ALARMS (bridge routed to k=2)", rule2 & ~gold_comp),
                    ("MISSES (comparison kept at k=8)", ~rule2 & gold_comp)):
    print(f"\n{label}: {mask.sum()}")
    for i in np.where(mask)[0][:8]:
        print("  -", held[i]["question"][:110])

exp_rand = frac * Fh[2].to_numpy() + (1 - frac) * Fh[8].to_numpy()   # per-question expected value
for name, ref in (("random routing", exp_rand), ("fixed k=8", Fh[8].to_numpy())):
    for lab, f in (("learned", f_lrn), ("rule", f_rule)):
        dd = f - ref
        bb = dd[idx].mean(axis=1)
        print(f"{lab} minus {name}: {dd.mean():+.3f}  [{np.percentile(bb, 2.5):+.3f}, {np.percentile(bb, 97.5):+.3f}]")