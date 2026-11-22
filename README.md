# Complexity-Aware Dynamic Top-k Retrieval for RAG (HotpotQA)

Lab external exam project. A lightweight, CPU-only study of whether adapting the **number of
retrieved documents (top-k)** to question complexity reduces cost without hurting accuracy.

**Inspired by:** Jeong et al., *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language
Models through Question Complexity*, NAACL 2024 (https://aclanthology.org/2024.naacl-long.389/,
code: https://github.com/starsuzi/Adaptive-RAG, Apache-2.0).

## Scope and honesty statement
- This is **not a reproduction** of Adaptive-RAG. The paper routes between no-retrieval, single-step
  and multi-step strategies with a trained T5 classifier, using Elasticsearch, a 5.2M-document index
  and FLAN-T5-XL/XXL on GPU. We did not run any of that.
- We borrow only the *idea* (match retrieval effort to question complexity) and apply it to the
  *amount of context*: fixed top-k vs. a rule that picks k per question.
- No code was copied from the Adaptive-RAG repository. Metrics re-implement the official HotpotQA
  answer normalization and F1 rules.

## Setup
Tested with Python 3.12 on Linux (i7-13620H, 16 GB RAM, no GPU).

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q                            # 9 tests, no model needed
```
Models download automatically on first run (flan-t5-base, ~1 GB) from Hugging Face.

## Data
HotpotQA, distractor setting, validation split, loaded from Hugging Face (`hotpotqa/hotpot_qa`).
Both subsets are 500 questions drawn from the same seed-42 shuffle and are disjoint.

```bash
python data/prepare_hotpotqa.py              # dev subset      -> data/processed/subset.json
python data/prepare_hotpotqa.py --heldout    # held-out subset -> data/processed/heldout.json
```
The retriever pools the paragraphs of each subset's 500 questions into one corpus (~4,900
paragraphs), so retrieval is not trivially easy.

## Run (in this order)
```bash
# 1. Fixed top-k baselines, k = 1,2,3,4,5,8 (about 35 min per subset on CPU; resumable via cache)
python scripts/run_baseline.py
python scripts/run_baseline.py --data data/processed/heldout.json --tag heldout

# 2. Proposed system (rule router) + paired bootstrap confidence intervals (seconds if cached)
python scripts/run_proposed.py
python scripts/run_proposed.py --data data/processed/heldout.json --tag heldout

# 3. Tables and plots
python scripts/make_plots.py --tag heldout

# 4. Clean latency benchmark (batch size 1, no cache, run on an otherwise idle machine, ~15-20 min)
python scripts/benchmark_latency.py

# 5. Analyses and ablation
python scripts/analyze_baseline.py
python scripts/run_complexity_cv.py
python scripts/analyze_heldout.py
python scripts/run_ablation.py

# 6. Demo (Gradio)
python app/demo.py
```
Every generation is cached in `results/cache.jsonl` keyed by (question id, exact documents), so all
analysis scripts finish in seconds when the cache is present. Latencies stored in the cache are NOT
used for the latency claim; only `benchmark_latency.py` is.

## System description
- **Retriever:** BM25 (`rank_bm25`), title + text indexed. Same for both systems.
- **Generator:** `google/flan-t5-base`, same prompt, greedy decoding, 512-token input window.
- **Baseline:** fixed top-k.
- **Proposed:** `RuleRouter` in `src/pipeline.py`. A text-only rule (`looks_comparison` in
  `src/complexity.py`: " or ", yes/no openers, cue words such as "both", "older", "than") sends
  comparison-like questions to k=2 and all others to k=8. HotpotQA's `type`/`level` labels are never
  used as inputs. The rule was fixed (see `results/rule_frozen.sha256`) before the held-out run.
- **Ablation:** a logistic-regression estimator on text and BM25-score features, trained on the dev
  subset, evaluated on the held-out subset.

## Results (held-out subset, 500 questions)
| System | F1 | EM | Prompt tokens | Retrieval recall |
|---|---|---|---|---|
| fixed k=2 | 0.312 | 0.238 | 271 | 0.562 |
| fixed k=4 | 0.340 | 0.274 | 462 | 0.678 |
| fixed k=5 | 0.349 | 0.278 | 497 | 0.719 |
| fixed k=8 | 0.363 | 0.286 | 512 | 0.802 |
| **rule router** | 0.359 | 0.280 | 449 | 0.722 |

- Router vs. fixed k=8: F1 difference -0.004 (95% CI [-0.020, +0.012], not significant) with 12.3%
  fewer prompt tokens.
- Mean end-to-end latency, 100 held-out questions, batch size 1: router 858 ms vs. fixed k=8 952 ms
  (difference -94 ms, 95% CI [-136, -56]). Router vs. fixed k=4: not distinguishable.
- Accuracy is not improved: the F1 difference from fixed k=8 is not statistically significant (-0.004, CI [-0.020, +0.012]), at lower cost..
- Gains over fixed k=4 and k=5 seen on the dev subset did not hold on the held-out subset.
- Absolute scores are low because flan-t5-base is a small generator.

## Limitations
- Single run on 500 held-out questions; one CPU laptop; one generator and one retriever.
- Fixed k above about 4 fills the 512-token window, so large k is cost-saturated; savings are
  measured against that regime.
- The rule has errors (about 73% precision and 84% recall for comparison questions on held-out);
  extending its cue list is untested and would need a fresh split.

## Folder structure
```
configs/default.yaml       settings (seed, subset size, model, k grid)
data/prepare_hotpotqa.py   dataset preparation
src/                       retriever, generator, complexity rule, pipeline, metrics
scripts/                   experiments, analysis, plots, packaging
app/demo.py                Gradio demo (main demo entry point)
tests/                     unit tests
results/                   CSV tables, plots, cache
report/ slides/            written deliverables
```

## Live latency demo

Activate `.venv`, then run:

```bash
python scripts/live_compare.py
```

Type any question (at most 300 characters); `q` or two consecutive empty lines exits.
Both systems generate fresh answers in three interleaved repeats on the same CPU model.
Use `--repeats 1` for a shorter run, or `--heldout-example` to freshly check and print
comparison, bridge and labeled rule-mistake examples. No results files are changed.
The table reports stage medians and full pipeline wall time, including bookkeeping,
with min/max across repeats. A gap within the larger observed spread is labeled noise;
this descriptive check is not a statistical significance test. Same-k runs imply no
context saving. Answers outside the pooled held-out corpus may be incorrect.

## Attribution
Base paper and idea: Jeong, Baek, Cho, Hwang, Park (NAACL 2024). Dataset: Yang et al., HotpotQA
(EMNLP 2018). Models: FLAN-T5 (Chung et al.). Retrieval: `rank_bm25`.
