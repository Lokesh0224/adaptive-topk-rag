import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
a = ap.parse_args()
sfx = f"_{a.tag}" if a.tag else ""
res = pathlib.Path("results")

base = pd.read_csv(res / f"baseline_per_question{sfx}.csv")
prop = pd.read_csv(res / f"proposed_per_question{sfx}.csv")
prop["system"] = "router"

# ---- summary table (every number comes from the CSVs) ----
cols = ["em", "f1", "recall", "ctx_recall", "tokens_used", "gen_ms"]
fixed = base.groupby("k")[cols].mean()
fixed.index = [f"fixed_k{k}" for k in fixed.index]
router = prop[cols].mean().to_frame("router").T
table = pd.concat([fixed, router]).round(3)
table.to_csv(res / f"summary_table{sfx}.csv")
print(table.to_string())

# ---- Plot 1: F1 vs tokens (the cost/accuracy frontier) ----
g = base.groupby("k").agg(f1=("f1", "mean"), tok=("tokens_used", "mean"))
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(g.tok, g.f1, "o-", color="tab:blue", label="fixed top-k")
for k, r in g.iterrows():
    ax.annotate(f"k={k}", (r.tok, r.f1), textcoords="offset points", xytext=(5, -12), fontsize=8)
ax.plot(prop.tokens_used.mean(), prop.f1.mean(), "*", color="tab:red", ms=16, label="rule router")
ax.set_xlabel("mean prompt tokens per question")
ax.set_ylabel("answer F1")
ax.set_title("Accuracy vs. cost")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(res / f"plot_f1_vs_tokens{sfx}.png", dpi=200); plt.close(fig)

# ---- Plot 2: F1 by question type ----
ks_show = [2, 4, 8]
rows = {f"fixed k={k}": base[base.k == k].groupby("type").f1.mean() for k in ks_show}
rows["router"] = prop.groupby("type").f1.mean()
t = pd.DataFrame(rows).T
ax = t.plot(kind="bar", figsize=(6.5, 4.2), rot=0)
ax.set_ylabel("answer F1"); ax.set_title("F1 by question type (type label used for analysis only)")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(res / f"plot_f1_by_type{sfx}.png", dpi=200); plt.close()

# ---- Plot 3: tokens and generation latency ----
sel = table.loc[["fixed_k2", "fixed_k4", "fixed_k5", "fixed_k8", "router"]]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
sel.tokens_used.plot(kind="bar", ax=axs[0], rot=30, color="tab:blue")
axs[0].set_ylabel("mean prompt tokens"); axs[0].set_title("Token usage")
sel.gen_ms.plot(kind="bar", ax=axs[1], rot=30, color="tab:orange")
axs[1].set_ylabel("mean generation ms (noisy; see latency benchmark)"); axs[1].set_title("Generation time")
for ax in axs: ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(res / f"plot_cost{sfx}.png", dpi=200); plt.close(fig)

print("\nsaved plots to results/")