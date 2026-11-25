"""DEV ONLY. Selection is fixed below before any sweep is executed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from src.retriever import BM25Retriever
from src.router_v2 import GRID
from src.router_v2_utils import (ROOT, read_json, source_sha, make_policy, cache_records,
                                baseline_frame, cached_rows, mean_stats, random_mix,
                                frontier_f1, write_json)

CRITERION = ("Among candidates with training mean prompt tokens <= frozen v1 training mean "
             "prompt tokens, maximize training mean F1; ties: fewer tokens, then candidate order. "
             "Five-fold CV repeats selection using training folds only, including the v1 budget.")


def select(summaries, budget):
    eligible = [i for i, r in enumerate(summaries) if r["tokens"] <= budget]
    if not eligible:
        raise RuntimeError("No candidate satisfies the v1 token budget")
    return min(eligible, key=lambda i: (-summaries[i]["f1"], summaries[i]["tokens"], i))


def main():
    if (ROOT / "results/router_v2_frozen.json").exists():
        raise RuntimeError("Frozen v2 already exists; refusing to retune")
    data = read_json("data/processed/subset.json")
    ret = BM25Retriever(data)
    ranked = [ret.rank(q["question"], 8) for q in data]
    base = baseline_frame("results/baseline_per_question.csv")
    cache = cache_records()
    v1 = pd.read_csv(ROOT / "results/proposed_per_question.csv").set_index("id").loc[[q["id"] for q in data]]
    params, outputs, summaries = [], [], []
    for value in range(30, 96, 5):
        for family, cap in [("score", None), ("hybrid", 2), ("hybrid", 3)]:
            p = {"family": family, "tau": value / 100, "grid": list(GRID)}
            if cap is not None:
                p["k_cap_comparison"] = cap
            df = cached_rows(data, ranked, make_policy(p), base, cache)
            stats = mean_stats(df)
            mix, fraction = random_mix(base, stats["tokens"])
            stats.update({"family": family, "tau": p["tau"], "k_cap_comparison": cap,
                          "gap_fixed_frontier": stats["f1"] - frontier_f1(base, stats["tokens"]),
                          "random_fraction_k2": fraction,
                          "gap_random_mix": stats["f1"] - mix.f1.mean() if mix is not None else None})
            params.append(p); outputs.append(df); summaries.append(stats)
    budget = float(v1.tokens_used.mean())
    chosen = select(summaries, budget)
    sweep = pd.DataFrame(summaries)
    sweep["within_v1_budget"] = sweep.tokens <= budget
    sweep.to_csv(ROOT / "results/router_v2_dev_sweep.csv", index=False)
    folds, validations = [], []
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(data), 1):
        training_stats = [mean_stats(df.iloc[train]) for df in outputs]
        train_budget = float(v1.iloc[train].tokens_used.mean())
        candidate = select(training_stats, train_budget)
        val = outputs[candidate].iloc[test]
        validations.append(val)
        folds.append({"fold": fold, **params[candidate], "train_v1_budget": train_budget, **mean_stats(val)})
    cv = mean_stats(pd.concat(validations))
    pd.DataFrame(folds).to_csv(ROOT / "results/router_v2_dev_cv.csv", index=False)
    obj = {"chosen_parameters": params[chosen], "selection_criterion": CRITERION,
           "source_sha256": source_sha(), "v1_dev_token_budget": budget,
           "dev_selected": summaries[chosen], "cv_estimate": cv,
           "status": "router_selected_coverage_not_fitted",
           "provenance": "Router tuning read dev questions/answers only; no held-out evaluation."}
    write_json("results/router_v2_frozen.json", obj, exclusive=True)
    print("DEV ONLY; no model loaded; stored answers checked against exact ranked-title cache keys.")
    print("Best five budget-eligible rows:")
    print(sweep[sweep.within_v1_budget].sort_values(["f1", "tokens"], ascending=[False, True]).head(5).to_string(index=False))
    print("CV pooled validation:", cv)
    print("Chosen:", params[chosen], "v1 token budget:", budget)
    print("Frozen SHA-256:", obj["source_sha256"])


if __name__ == "__main__":
    main()
