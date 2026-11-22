import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.retriever import BM25Retriever
from src.complexity import feature_dict, looks_comparison

data = json.load(open("data/processed/subset.json"))
ret = BM25Retriever(data)
ids, feats, comp_rule = [], [], []
for q in data:
    docs = ret.rank(q["question"], 8)
    feats.append(feature_dict(q["question"], [d["score"] for d in docs]))
    comp_rule.append(looks_comparison(q["question"]))
    ids.append(q["id"])
X = pd.DataFrame(feats, index=ids)
comp_rule = pd.Series(comp_rule, index=ids)

df = pd.read_csv("results/baseline_per_question.csv")
F = df.pivot(index="id", columns="k", values="f1").loc[ids]
T = df.pivot(index="id", columns="k", values="tokens_used").loc[ids]
gold_type = df.drop_duplicates("id").set_index("id")["type"].loc[ids]
n = len(ids)
Fn, Tn = F.to_numpy(), T.to_numpy()
col = {k: i for i, k in enumerate(F.columns)}

y = (F[2] >= F[8]).astype(int)          # target: is k=2 at least as good as k=8?
print(f"target balance: {y.mean():.1%} of questions have F1(k=2) >= F1(k=8)")

# --- out-of-fold probabilities (every question scored by a model that never saw it) ---
p = np.zeros(n)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
for tr, te in skf.split(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(X.iloc[tr], y.iloc[tr])
    p[te] = m.predict_proba(X.iloc[te])[:, 1]
print(f"estimator AUC (out-of-fold): {roc_auc_score(y, p):.3f}")

# --- how good is the text-only comparison detector vs the gold type label? ---
print("\nrule-based comparison detector vs gold type (evaluation only):")
print(pd.crosstab(gold_type, comp_rule, rownames=["gold"], colnames=["detector says comparison"]).to_string())

fixed_tok = np.array([T[k].mean() for k in F.columns])
fixed_f1 = np.array([F[k].mean() for k in F.columns])


def evaluate(kchoice):
    c = np.array([col[k] for k in kchoice])
    f1, tok = Fn[np.arange(n), c].mean(), Tn[np.arange(n), c].mean()
    return f1, tok, f1 - np.interp(tok, fixed_tok, fixed_f1)


rows = []
for frac in np.arange(0.0, 1.01, 0.1):                      # fraction routed to k=2
    thr = np.quantile(p, 1 - frac) if 0 < frac < 1 else (-1 if frac == 1 else 2)
    kch = np.where(p >= thr, 2, 8) if 0 < frac < 1 else np.full(n, 2 if frac == 1 else 8)
    f1, tok, gain = evaluate(kch)
    rf = frac * F[2].mean() + (1 - frac) * F[8].mean()      # random-routing expectation
    rt = frac * T[2].mean() + (1 - frac) * T[8].mean()
    rows.append({"policy": "estimator", "frac_k2": round(frac, 1), "F1": f1, "tokens": tok,
                 "gain_vs_fixed": gain, "random_F1": rf, "random_tokens": rt})
tab = pd.DataFrame(rows).round(3)
print("\n== Estimator: route to k=2 vs k=8 (out-of-fold) ==")
print(tab.drop(columns="policy").to_string(index=False))

print("\n== Reference policies ==")
for name, flag in [("rule detector (text only)", comp_rule),
                   ("gold type (not deployable, analysis only)", gold_type == "comparison")]:
    f1, tok, gain = evaluate(np.where(flag, 2, 8))
    print(f"{name}: routed to k=2 = {flag.mean():.1%}  F1={f1:.3f}  tokens={tok:.0f}  gain_vs_fixed={gain:+.3f}")
print(f"fixed k=8: F1={F[8].mean():.3f} tokens={T[8].mean():.0f}")

tab.to_csv("results/complexity_frontier.csv", index=False)
pd.DataFrame({"p_small_ok": p, "y": y}, index=ids).to_csv("results/complexity_oof.csv")