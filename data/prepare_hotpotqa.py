# import json, random, pathlib, yaml
# from datasets import load_dataset

# cfg = yaml.safe_load(open("configs/default.yaml"))
# d = cfg["data"]

# print("Loading HotpotQA from Hugging Face...")
# ds = load_dataset(d["hf_name"], d["hf_config"], split=d["hf_split"])

# idx = list(range(len(ds)))
# random.Random(cfg["seed"]).shuffle(idx)
# idx = idx[: cfg["n_questions"]]

# subset = []
# for i in idx:
#     ex = ds[i]
#     paras = [
#         {"title": t, "text": " ".join(s)}
#         for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])
#     ]
#     gold = sorted(set(ex["supporting_facts"]["title"]))
#     subset.append({
#         "id": ex["id"], "question": ex["question"], "answer": ex["answer"],
#         "type": ex["type"], "level": ex["level"],
#         "gold_titles": gold, "paragraphs": paras,
#     })

# out = pathlib.Path(d["subset_path"])
# out.parent.mkdir(parents=True, exist_ok=True)
# json.dump(subset, open(out, "w"))
# print(f"Wrote {len(subset)} questions to {out}")

import json, random, pathlib, argparse, yaml
from datasets import load_dataset

cfg = yaml.safe_load(open("configs/default.yaml"))
d = cfg["data"]
ap = argparse.ArgumentParser()
ap.add_argument("--heldout", action="store_true",
                help="questions n..2n of the same shuffle (disjoint from the dev subset)")
a = ap.parse_args()

print("Loading HotpotQA from Hugging Face...")
ds = load_dataset(d["hf_name"], d["hf_config"], split=d["hf_split"])
idx = list(range(len(ds)))
random.Random(cfg["seed"]).shuffle(idx)
n = cfg["n_questions"]
idx = idx[n:2 * n] if a.heldout else idx[:n]

subset = []
for i in idx:
    ex = ds[i]
    paras = [{"title": t, "text": " ".join(s)}
             for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
    subset.append({
        "id": ex["id"], "question": ex["question"], "answer": ex["answer"],
        "type": ex["type"], "level": ex["level"],
        "gold_titles": sorted(set(ex["supporting_facts"]["title"])), "paragraphs": paras,
    })

out = pathlib.Path("data/processed/heldout.json" if a.heldout else d["subset_path"])
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(subset, open(out, "w"))
print(f"Wrote {len(subset)} questions to {out}")