Generated on 2026-11-22 from commit no commits (client date and read-only `git log -1`; see V-git).

# PROJECT STATUS: Complexity-Aware Dynamic Top-k Retrieval for RAG on HotpotQA

## Evidence and verification record

All empirical values below are read from the named results file or from the verification commands identified here. Rounded values are display formatting of those observations. Section numbers, identifiers, version strings, question text, code literals, and the requested presentation duration are not experimental measurements.

- **V-source:** read `configs/default.yaml`, `requirements.txt`, `README.md`, `pytest.ini`, `.gitignore`, and every Python file in `src/`, `scripts/`, `app/`, `tests/`, plus `data/prepare_hotpotqa.py`; AST inspection lists public definitions. No external paper claims were independently checked.
- **V-inventory:** project-local `find`, `ls`, and Python `Path.stat`, CSV-reader row counts, and JSON inspection. Inventory excludes `.venv`, `.git`, `__pycache__`, and `data/raw`. No files outside this project were inspected to verify deliverables or fresh installation. The supplied task attachment was read as the instruction source.
- **V-git:** `git status --short` shows all project source/data/results untracked; `git log -1 --format='%H %cs'` fails because branch `master` has no commits. No commit or push performed.
- **V-env:** `command -v python` / `python --version` failed in the initial shell; `.venv/bin/python --version` and `importlib.metadata.version` succeeded. Use the existing virtual environment for presentation.
- **V-data:** JSON counts, ID-set intersection, and distinct `(title,text)` paragraph counts computed from both processed files; configuration and data-preparation script read via V-source.
- **V-freeze:** `sha256sum src/complexity.py` compared with `results/rule_frozen.sha256`; file timestamps inspected via `stat` and Python. Timestamps support ordering but are not immutable provenance.
- **V-test:** `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider` returned `9 passed in 0.14s`. Cache writing was disabled to preserve existing files.
- **V-proposed:** executed the actual `scripts/run_proposed.py` via `runpy.run_path`, with its normal held-out arguments, after replacing `pandas.DataFrame.to_csv` with a print-only function. This preserved the existing results CSV while executing retrieval, routing, cached answering, scoring and paired bootstrap. Output explicitly included `WRITE SUPPRESSED: results/proposed_per_question_heldout.csv`. Separately checked every routed held-out cache key: no misses (V-cache). No evaluation answer was freshly generated.
- **V-cache:** rebuilt held-out BM25 rankings, selected policy k and checked `src.generator.cache_key` membership in `results/cache.jsonl`; observed `HELDOUT_ROUTER_CACHE_MISSES 0`. Cache line count obtained by Python iteration.
- **V-analysis:** read-only pandas aggregation of stored dev/held-out per-question CSVs, detector crosstab, OOF AUC calculation, and paired latency bootstrap from `results/latency_raw.csv`, following `scripts/analyze_heldout.py`.
- **V-ablation:** `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_ablation.py`; fits the inexpensive estimator and reuses baseline CSV answers; does not load or generate with the language model. Results printed to terminal only, transcribed below.
- **V-demo:** launched the actual `app/demo.py` in a bounded subprocess using the virtual environment, with bytecode writing disabled and unbuffered output; polled its local HTTP endpoint; obtained successful HTTP response, then terminated and waited for the subprocess. No import error occurred. No browser click or live answer callback was tested.
- **V-examples:** called the real `src.pipeline.AdaptiveRAG.run` on selected held-out records using the BM25 retriever, rule policy and initialized `Generator` from V-proposed. Answers came from the existing cache. Selection used stored gold labels/scores for rehearsal only.

## 1. Summary

This is a CPU-only experiment adapting retrieval depth using question wording: comparison-like questions receive a small context and other questions receive a larger context. It borrows the complexity-dependent effort idea attributed to Adaptive-RAG in `README.md`, rather than reproducing that paper's architecture or experiments. On the held-out set, router F1 is **0.359** versus **0.363** for fixed k=8, using **448.738** versus **511.678** mean prompt tokens (`results/summary_table_heldout.csv`); savings are **12.3%**, and the paired F1 difference is **-0.004, CI [-0.020, +0.012]** (V-proposed). This supports a modest cost reduction with no statistically detected accuracy change in this experiment, not proof of equal accuracy or an accuracy improvement. Generalization remains limited by a small evaluation set, pooled distractor corpus, a small generator and prompt truncation.

## 2. Architecture

| Component | Exact implementation and behavior |
| --- | --- |
| Data | `data/prepare_hotpotqa.py`: top-level Hugging Face HotpotQA distractor validation loading; seed-based shuffle; dev prefix or next held-out slice; normalizes paragraph text and supporting titles. Both processed JSONs contain question, answer, type, level, gold titles and paragraphs. |
| Retrieval | `src/retriever.py`: `tokenize`, `BM25Retriever.__init__`, `BM25Retriever.rank`. Deduplicates paragraphs by `(title,text)`, indexes title plus text using `BM25Okapi`; lowercase alphanumeric tokenizer with a small stopword set. Each split has its own pooled corpus. |
| Generator | `src/generator.py`: `Generator.__init__`, `Generator._warmup`, `Generator.answer`, `Generator.docs_in_window`; `prompt_parts`, `build_prompt`, `cache_key`. Loads `google/flan-t5-base`, in evaluation mode, uses `torch.no_grad`, and default `model.generate` behavior without sampling arguments. Runs on the default CPU device. Input cap **512** tokens, output cap **32**, CPU thread count **10**, brief warmup with **2** generations capped at **4** output tokens (V-source: generator source/config read). |
| Prompt | Exact instruction: `Answer the question using the context. Give a short answer (a few words, or yes/no).` Then `Question: ...`, `Context:`, ranked `[title] text` paragraphs, and `Answer:`. The tokenizer right-truncates the whole prompt; trailing context and even the final answer cue can be cut off. |
| Baseline | `src/pipeline.py`: `FixedK.choose`, `AdaptiveRAG.run`; `scripts/run_baseline.py` evaluates each configured fixed k and writes per-question and summary CSVs. Fixed values **1, 2, 3, 4, 5, 8** are read from `configs/default.yaml` by V-source and present in `results/baseline_summary_heldout.csv`. |
| Proposed policy | `src/complexity.py`: `looks_comparison`; `src/pipeline.py`: `RuleRouter.choose`. Literal ` or `, a yes/no opener, or one of `both, same, older, younger, either, than, taller, newer` sends the question to k=2; otherwise k=8 (V-source). Policy does not read gold type, level, answer or support labels. |
| Shared pipeline | `AdaptiveRAG.run` always ranks the maximum retrieval depth first, then slices by policy; hence the rule primarily reduces generator context rather than BM25 work. Returns answer/cache fields, selected titles, retrieval time and estimator time. |
| Learned ablation | `src/complexity.py`: `text_features`, `score_features`, `feature_dict`. Word/capital/comma/digit counts, comparison cues and BM25 score ratios; `scripts/run_complexity_cv.py` performs dev out-of-fold analysis; `scripts/run_ablation.py`: `load`, `evaluate` trains standardized, balanced logistic regression on dev and evaluates held-out. Target: cached F1 at k=2 is at least F1 at k=8. Selects the same held-out routing share as the rule by ranking probabilities; no deployable threshold or model artifact is saved. Numerical settings come from V-source. |
| Metrics | `src/metrics.py`: `normalize_answer`, `exact_match`, `f1_score`, `retrieval_recall`, `all_gold_hit`. Answer metrics are normalized EM/token F1; yes/no/noanswer mismatches receive no partial F1. Retrieval recall is the fraction of supporting titles retrieved. `ctx_recall` counts supporting titles among paragraphs whose beginning lies inside the token window; this does not certify that the required supporting sentence survived truncation. |
| UI | `app/demo.py`: `run` executes router and fixed reference and displays answers, tokens, timings and selected titles; top-level Gradio interface; uses held-out corpus. Free text is accepted, with in-memory answer reuse after first execution. |

## 3. File map and inventory

Each included file is listed below. Public definitions include public methods; constructors are described in the architecture. Script-level helpers are listed even though these scripts execute work on import and are not clean library APIs. Empty `report/` and `slides/` directories are present. The raw-data directory is intentionally excluded; no claim is made about its contents (V-inventory).

| File | Purpose / public API |
| --- | --- |
| `.gitignore` | Excludes virtual environment, raw data, bytecode, model weights and cache directory. |
| `.pytest_cache/.gitignore` | Existing pytest cache exclusion marker. |
| `.pytest_cache/CACHEDIR.TAG` | Existing cache-directory signature. |
| `.pytest_cache/README.md` | Existing pytest cache explanation. |
| `.pytest_cache/v/cache/lastfailed` | Existing pytest failure-cache state; not current test evidence. |
| `.pytest_cache/v/cache/nodeids` | Existing pytest collected-node cache; not current test evidence. |
| `README.md` | Project scope, setup, experiment/demo commands, headline results and attribution. |
| `app/demo.py` | Gradio interface comparing rule routing with fixed reference. Public definitions: `run`. |
| `configs/default.yaml` | Dataset, sampling seed/size, generator limits and fixed retrieval grid. |
| `data/prepare_hotpotqa.py` | Downloads/transforms HotpotQA and creates disjoint shuffled subsets; top-level CLI, no public functions. Public definitions: none (top-level CLI/package marker). |
| `data/processed/heldout.json` | Stored held-out questions, gold answers/support titles and candidate paragraphs. |
| `data/processed/subset.json` | Stored development questions, gold answers/support titles and candidate paragraphs. |
| `pytest.ini` | Adds project root to Python import path and restricts test discovery to tests/. |
| `requirements.txt` | Pinned Python dependencies and CPU Torch extra index. |
| `results/baseline.log` | Historical dev baseline terminal log with progress output. |
| `results/baseline_heldout.log` | Historical held-out baseline terminal log with progress output. |
| `results/baseline_per_question.csv` | Development fixed-depth answer, metric, token and historical timing records. |
| `results/baseline_per_question_heldout.csv` | Held-out fixed-depth per-question records. |
| `results/baseline_per_question_n20.csv` | Small preliminary baseline per-question records; not headline evaluation. |
| `results/baseline_summary.csv` | Aggregated development fixed-depth results. |
| `results/baseline_summary_heldout.csv` | Aggregated held-out fixed-depth results. |
| `results/baseline_summary_n20.csv` | Aggregated preliminary small-run baseline results. |
| `results/cache.jsonl` | Persistent historical generation answers and accounting records; preserved. |
| `results/complexity_frontier.csv` | Development out-of-fold learned routing sweep and expected random frontier. |
| `results/complexity_oof.csv` | Development out-of-fold small-context probabilities and training target labels. |
| `results/latency_raw.csv` | Clean benchmark question/system/repeat timing measurements. |
| `results/latency_summary.csv` | Clean benchmark median-repeat aggregate latency/token table. |
| `results/oracle_labels.csv` | Development best achievable fixed-grid F1 and smallest maximizing depth; uses gold answers. |
| `results/plot_cost_heldout.png` | Token and noisy historical generation-time panels; timing panel is not benchmark evidence. |
| `results/plot_f1_by_type_heldout.png` | Held-out F1 by gold type for selected systems. |
| `results/plot_f1_vs_tokens_heldout.png` | Held-out fixed/rule F1 versus prompt tokens. |
| `results/proposed_per_question.csv` | Development rule-router per-question records. |
| `results/proposed_per_question_heldout.csv` | Held-out rule-router per-question records. |
| `results/rule_frozen.sha256` | Recorded complexity-source checksum. |
| `results/summary_table_heldout.csv` | Combined held-out fixed/router means, including noisy historical generation timing. |
| `scripts/analyze_baseline.py` | Dev fixed-depth/type/oracle analysis; writes oracle_labels.csv. Public definitions: `boot`. |
| `scripts/analyze_heldout.py` | Prints paired latency/type comparisons and held-out detector confusion matrix; no saved output. Public definitions: `ci`. |
| `scripts/benchmark_latency.py` | Uncached interleaved repeated inference benchmark; writes latency raw/summary CSVs; not run now. Public definitions: none (top-level CLI/package marker). |
| `scripts/make_plots.py` | Produces summary CSV and held-out cost/F1/type plots. Public definitions: none (top-level CLI/package marker). |
| `scripts/package.py` | Builds parent-directory ZIP; omits data/raw, data/processed, models, environments and logs; not run now. Public definitions: none (top-level CLI/package marker). |
| `scripts/run_ablation.py` | Dev-trained logistic estimator vs rule/random/fixed held-out comparison; prints only. Public definitions: `load`, `evaluate`. |
| `scripts/run_baseline.py` | Fixed-depth evaluation, cache use and per-question/summary output; not run now. Public definitions: none (top-level CLI/package marker). |
| `scripts/run_complexity_cv.py` | Dev stratified out-of-fold estimator and routing frontier; saves predictions/frontier. Public definitions: `evaluate`. |
| `scripts/run_proposed.py` | Rule pipeline replay/evaluation and paired bootstrap; normally rewrites proposed CSV. Public definitions: `ci`. |
| `scripts/smoke_test.py` | Standalone fresh model sanity generation; not run now. Public definitions: none (top-level CLI/package marker). |
| `scripts/time_check.py` | Uncached context-length timing probe; not run now, not clean headline timing source. Public definitions: none (top-level CLI/package marker). |
| `src/__init__.py` | Empty package marker. Public definitions: none (top-level CLI/package marker). |
| `src/complexity.py` | Comparison detector and text/BM25 score features. Public definitions: `text_features`, `score_features`, `feature_dict`, `looks_comparison`. |
| `src/generator.py` | Model loading, prompt construction, truncation accounting, generation and JSONL answer cache. Public definitions: `prompt_parts`, `build_prompt`, `cache_key`, `Generator (docs_in_window, answer)`. |
| `src/metrics.py` | Normalized answer metrics and supporting-title retrieval metrics. Public definitions: `normalize_answer`, `exact_match`, `f1_score`, `retrieval_recall`, `all_gold_hit`. |
| `src/pipeline.py` | Fixed/rule policies and shared retrieval/routing/answer execution. Public definitions: `FixedK (choose)`, `RuleRouter (choose)`, `AdaptiveRAG (run)`. |
| `src/retriever.py` | Tokenized BM25 indexing and ranked paragraph retrieval. Public definitions: `tokenize`, `BM25Retriever (rank)`. |
| `tests/test_metrics.py` | Answer/support metric tests and toy BM25 retrieval. Public definitions: `test_normalize`, `test_em`, `test_f1_partial`, `test_f1_yes_no_no_partial_credit`, `test_recall`, `test_retriever_finds_gold`. |
| `tests/test_pipeline.py` | Comparison cues, fake-component routing and retrieval-prefix test. Public definitions: `FakeRet (rank)`, `FakeGen (answer)`, `test_comparison_rule`, `test_router_picks_k`, `test_topk_is_prefix_of_larger_k`. |
| `PROJECT_STATUS.md` | This verified handoff, limitations and live-presentation plan. |

### Directory tree

Paths are relative to the project root; excluded trees are omitted (V-inventory). The status document is the sole new deliverable from this audit.

```text
.gitignore
.pytest_cache/.gitignore
.pytest_cache/CACHEDIR.TAG
.pytest_cache/README.md
.pytest_cache/v/cache/lastfailed
.pytest_cache/v/cache/nodeids
README.md
app/demo.py
configs/default.yaml
data/prepare_hotpotqa.py
data/processed/heldout.json
data/processed/subset.json
pytest.ini
requirements.txt
results/baseline.log
results/baseline_heldout.log
results/baseline_per_question.csv
results/baseline_per_question_heldout.csv
results/baseline_per_question_n20.csv
results/baseline_summary.csv
results/baseline_summary_heldout.csv
results/baseline_summary_n20.csv
results/cache.jsonl
results/complexity_frontier.csv
results/complexity_oof.csv
results/latency_raw.csv
results/latency_summary.csv
results/oracle_labels.csv
results/plot_cost_heldout.png
results/plot_f1_by_type_heldout.png
results/plot_f1_vs_tokens_heldout.png
results/proposed_per_question.csv
results/proposed_per_question_heldout.csv
results/rule_frozen.sha256
results/summary_table_heldout.csv
scripts/analyze_baseline.py
scripts/analyze_heldout.py
scripts/benchmark_latency.py
scripts/make_plots.py
scripts/package.py
scripts/run_ablation.py
scripts/run_baseline.py
scripts/run_complexity_cv.py
scripts/run_proposed.py
scripts/smoke_test.py
scripts/time_check.py
src/__init__.py
src/complexity.py
src/generator.py
src/metrics.py
src/pipeline.py
src/retriever.py
tests/test_metrics.py
tests/test_pipeline.py
PROJECT_STATUS.md
report/ (empty)
slides/ (empty)
```

### Results file sizes

Exact byte sizes from V-inventory, before this document was created:

| Source file | Bytes (V-inventory) |
| --- | --- |
| results/baseline.log | 189918 |
| results/baseline_heldout.log | 164970 |
| results/baseline_per_question.csv | 454025 |
| results/baseline_per_question_heldout.csv | 452976 |
| results/baseline_per_question_n20.csv | 17832 |
| results/baseline_summary.csv | 460 |
| results/baseline_summary_heldout.csv | 461 |
| results/baseline_summary_n20.csv | 400 |
| results/cache.jsonl | 1898392 |
| results/complexity_frontier.csv | 580 |
| results/complexity_oof.csv | 23063 |
| results/latency_raw.csv | 93104 |
| results/latency_summary.csv | 169 |
| results/oracle_labels.csv | 19999 |
| results/plot_cost_heldout.png | 75157 |
| results/plot_f1_by_type_heldout.png | 45803 |
| results/plot_f1_vs_tokens_heldout.png | 79950 |
| results/proposed_per_question.csv | 88348 |
| results/proposed_per_question_heldout.csv | 87789 |
| results/rule_frozen.sha256 | 84 |
| results/summary_table_heldout.csv | 383 |

### CSV schemas and row counts

Counts exclude the header; blank leading headers denote an exported DataFrame index (V-inventory; each row names its source file).

| Source CSV | Data rows | Exact header |
| --- | --- | --- |
| results/baseline_per_question.csv | 3000 | `system,id,type,level,k,pred,gold,em,f1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens_used,tokens_full,truncated,gen_ms,ret_ms` |
| results/baseline_per_question_heldout.csv | 3000 | `system,id,type,level,k,pred,gold,em,f1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens_used,tokens_full,truncated,gen_ms,ret_ms` |
| results/baseline_per_question_n20.csv | 120 | `system,id,type,level,k,pred,gold,em,f1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens_used,tokens_full,truncated,gen_ms,ret_ms` |
| results/baseline_summary.csv | 6 | `k,EM,F1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens,truncated,gen_ms` |
| results/baseline_summary_heldout.csv | 6 | `k,EM,F1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens,truncated,gen_ms` |
| results/baseline_summary_n20.csv | 6 | `k,EM,F1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens,truncated,gen_ms` |
| results/complexity_frontier.csv | 11 | `policy,frac_k2,F1,tokens,gain_vs_fixed,random_F1,random_tokens` |
| results/complexity_oof.csv | 500 | `,p_small_ok,y` |
| results/latency_raw.csv | 1200 | `rep,id,system,k,total_ms,gen_ms,tokens` |
| results/latency_summary.csv | 4 | `system,mean_ms,p50_ms,p95_ms,tokens` |
| results/oracle_labels.csv | 500 | `id,oracle_k,best_f1,type` |
| results/proposed_per_question.csv | 500 | `id,system,type,level,k,pred,gold,em,f1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens_used,tokens_full,truncated,gen_ms,ret_ms,est_ms` |
| results/proposed_per_question_heldout.csv | 500 | `id,system,type,level,k,pred,gold,em,f1,recall,all_gold,ctx_recall,ctx_all_gold,docs_seen,tokens_used,tokens_full,truncated,gen_ms,ret_ms,est_ms` |
| results/summary_table_heldout.csv | 7 | `,em,f1,recall,ctx_recall,tokens_used,gen_ms` |

PNG inventory: `results/plot_f1_vs_tokens_heldout.png`, `results/plot_f1_by_type_heldout.png`, `results/plot_cost_heldout.png` (V-inventory). Plots were listed, not visually revalidated; the cost plot's generation-time panel is based on noisy cached times.

## 4. Experimental protocol and provenance

- Dev: **500** questions and **4,922** unique paragraphs; held-out: **500** questions and **4,897** unique paragraphs; **0** overlapping question IDs (V-data: processed JSON inspection). Dev gold types: **404** bridge, **96** comparison; held-out: **399** bridge, **101** comparison (V-data; also per-question result CSVs). Disjoint IDs do not imply disjoint paragraph content or independent topic distributions.
- Seed **42** and split size **500** were read from config and preparation code (V-source). The script shuffles the source validation indices once, then uses the prefix for dev and the next slice for held-out. Actual ID disjointness was checked, but the original Hugging Face shuffle was not downloaded and rerun.
- Rule tuning on dev is stated in project context/README; no tuning log or immutable pre-registration exists. Rule marker mtime is **2026-11-14 13:54:16.400651 +05:30**; held-out per-question baseline mtime is **2026-11-14 14:36:13.755036 +05:30** (V-freeze). This is consistent with the marker predating held-out results; it cannot establish when evaluation first began or exclude prior held-out access.
- Current SHA-256 is `e169a134517d205ccdb6d9561fc56e38449eb5f7a0775a87edcda2e351c1f755`, matching `results/rule_frozen.sha256` (V-freeze). The marker freezes `src/complexity.py` only, not the policy implementation/configuration, data, dependencies or cache.
- Accuracy comparisons use **10,000** paired bootstrap resamples, NumPy seed **42**, percentile endpoints **2.5/97.5**, nominal **95%** CIs (V-source: `scripts/run_proposed.py`; V-proposed). Each pair is the same question under router and fixed reference. These are individual, unadjusted comparisons, with no equivalence margin or non-inferiority test.
- Trust latency only from `scripts/benchmark_latency.py` artifacts: **100** held-out questions, **3** repeats, batch size **1**, sample seed **42**; systems interleaved in a fixed order per question; per-question median over repeats, then mean/p50/p95 across questions (`results/latency_raw.csv`, `results/latency_summary.csv`; V-source, V-analysis). Model warmup/loading is outside the timed measurements.
- Benchmark `total_ms` is retrieval plus estimator plus tokenization/generation timer. It excludes post-generation bookkeeping and some Python overhead, so it is not complete UI response time. CPU idleness during the historical benchmark cannot be independently established from the artifacts.
- `gen_ms` in baseline/proposed summaries and `summary_table_heldout.csv` is **not trustworthy for latency comparison**: cache entries retain historical generation times, and the user reports shared CPU contention in some runs. Current cached evaluation duration measures cache replay/retrieval, not fresh inference. Do not use `scripts/time_check.py` or those cached columns as the headline benchmark.

## 5. Results

### Held-out accuracy, retrieval and prompt cost

Source for every value: `results/summary_table_heldout.csv`; fixed rows also agree with `results/baseline_summary_heldout.csv`. Recall is title retrieval recall, not answer accuracy. Tokens are mean input tokens actually used after truncation.

| System | EM | F1 | recall | ctx_recall | Tokens |
| --- | --- | --- | --- | --- | --- |
| fixed_k1 | 0.214 | 0.285 | 0.392 | 0.392 | 159.840 |
| fixed_k2 | 0.238 | 0.312 | 0.562 | 0.562 | 270.582 |
| fixed_k3 | 0.258 | 0.326 | 0.636 | 0.633 | 386.020 |
| fixed_k4 | 0.274 | 0.340 | 0.678 | 0.667 | 461.546 |
| fixed_k5 | 0.278 | 0.349 | 0.719 | 0.690 | 497.252 |
| fixed_k8 | 0.286 | 0.363 | 0.802 | 0.695 | 511.678 |
| router | 0.280 | 0.359 | 0.722 | 0.646 | 448.738 |

### Dev results

Fixed values: `results/baseline_summary.csv`. Router values: read-only means from `results/proposed_per_question.csv` (V-analysis), displayed at the same precision. These are development results, not a second untouched test set.

| System | EM | F1 | recall | ctx_recall | Tokens |
| --- | --- | --- | --- | --- | --- |
| fixed k=1 | 0.226 | 0.285 | 0.404 | 0.404 | 162.792 |
| fixed k=2 | 0.240 | 0.303 | 0.573 | 0.573 | 275.248 |
| fixed k=3 | 0.244 | 0.305 | 0.634 | 0.633 | 383.522 |
| fixed k=4 | 0.262 | 0.319 | 0.678 | 0.671 | 464.652 |
| fixed k=5 | 0.280 | 0.346 | 0.724 | 0.693 | 498.326 |
| fixed k=8 | 0.292 | 0.361 | 0.818 | 0.706 | 511.954 |
| router | 0.298 | 0.367 | 0.738 | 0.663 | 452.760 |

### Held-out paired router minus fixed differences

Every entry below is from V-proposed, with source inputs `results/proposed_per_question_heldout.csv`, `results/baseline_per_question_heldout.csv`, and cache-replayed pipeline outputs. None of these accuracy CIs excludes zero.

| Reference | F1 difference and 95% CI | EM difference and 95% CI | Prompt tokens saved |
| --- | --- | --- | --- |
| fixed k=8 | -0.004 [-0.020, +0.012] | -0.006 [-0.022, +0.008] | 12.3% |
| fixed k=5 | +0.011 [-0.008, +0.030] | +0.002 [-0.016, +0.020] | 9.8% |
| fixed k=4 | +0.020 [-0.002, +0.041] | +0.006 [-0.014, +0.026] | 2.8% |

### Clean latency benchmark

All cells below come from `results/latency_summary.csv`. Tokens differ from the full held-out table because this is the benchmark sample.

| System | Mean ms | p50 ms | p95 ms | Mean tokens |
| --- | --- | --- | --- | --- |
| fixed_k2 | 540.1 | 513.4 | 843.5 | 265.4 |
| fixed_k4 | 877.1 | 860.2 | 1150.7 | 459.6 |
| fixed_k8 | 952.2 | 916.4 | 1146.3 | 510.6 |
| router | 858.3 | 872.6 | 1116.5 | 460.8 |

Paired latency differences, using per-question median repeats and **10,000** resamples at seed **42** (V-analysis, `results/latency_raw.csv`): router minus fixed k=8 is **-93.863534 ms**, CI **[-136.467968, -55.500490] ms**; router minus fixed k=4 is **-18.846363 ms**, CI **[-77.130353, +36.361696] ms**. The former excludes zero, the latter does not. Displaying whole milliseconds yields the requested headline **-94 [-136, -56] ms** from the same source, not a new measurement.

### Held-out results by gold question type

No dedicated per-type CSV exists. The information is stored at the per-question level and plotted in `results/plot_f1_by_type_heldout.png`; `scripts/run_proposed.py` prints router type means and `scripts/analyze_heldout.py` prints fixed comparison analyses. The table below is freshly aggregated by V-analysis from `results/baseline_per_question_heldout.csv` and `results/proposed_per_question_heldout.csv`, so it is reproducible rather than relying on an old terminal session.

| System | Gold type | Questions | EM | F1 | recall | ctx_recall | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed k=1 | bridge | 399 | 0.163 | 0.232 | 0.404 | 0.404 | 165.774 |
| fixed k=1 | comparison | 101 | 0.416 | 0.495 | 0.347 | 0.347 | 136.396 |
| fixed k=2 | bridge | 399 | 0.185 | 0.261 | 0.560 | 0.560 | 279.647 |
| fixed k=2 | comparison | 101 | 0.446 | 0.516 | 0.569 | 0.569 | 234.772 |
| fixed k=3 | bridge | 399 | 0.206 | 0.274 | 0.628 | 0.624 | 397.000 |
| fixed k=3 | comparison | 101 | 0.465 | 0.532 | 0.668 | 0.668 | 342.644 |
| fixed k=4 | bridge | 399 | 0.233 | 0.298 | 0.665 | 0.652 | 470.366 |
| fixed k=4 | comparison | 101 | 0.436 | 0.502 | 0.728 | 0.728 | 426.703 |
| fixed k=5 | bridge | 399 | 0.243 | 0.313 | 0.697 | 0.668 | 501.524 |
| fixed k=5 | comparison | 101 | 0.416 | 0.490 | 0.807 | 0.777 | 480.376 |
| fixed k=8 | bridge | 399 | 0.253 | 0.331 | 0.773 | 0.672 | 511.637 |
| fixed k=8 | comparison | 101 | 0.416 | 0.490 | 0.916 | 0.787 | 511.842 |
| router | bridge | 399 | 0.241 | 0.321 | 0.751 | 0.662 | 492.361 |
| router | comparison | 101 | 0.436 | 0.512 | 0.609 | 0.584 | 276.406 |

### Learned-estimator ablation

Held-out ablation results were **printed to terminal only** by `scripts/run_ablation.py`; no held-out ablation CSV/model exists. V-ablation reran the inexpensive script and recorded:

| System / diagnostic | Observed result (V-ablation) |
| --- | --- |
| Held-out learned AUC | 0.593 |
| Share assigned small k, rule and learned | 23.4% |
| Fixed large-k reference | F1 0.363; mean tokens 512 |
| Random routing expectation | F1 0.351; mean tokens 455 |
| Learned estimator | F1 0.370; mean tokens 450 |
| Rule router | F1 0.359; mean tokens 449 |
| Rule minus learned F1 | -0.011; CI [-0.024, +0.001] |
| Learned minus random expectation F1 | +0.019; CI [+0.007, +0.031] |
| Rule minus random expectation F1 | +0.008; CI [-0.006, +0.022] |
| Learned minus fixed large-k F1 | +0.007; CI [-0.006, +0.020] |

These outputs do not establish learned superiority over the rule or the fixed reference. Random-routing numbers are an analytical expectation, not a measured randomized run. The target includes ties where both systems fail, so AUC is not a direct comparison-type classification score.

Dev estimator artifacts do exist: `results/complexity_oof.csv` stores predictions and labels; V-analysis computes OOF AUC **0.5894777265745008**, distinct from the held-out AUC above. `results/complexity_frontier.csv` stores the dev routing sweep:

| policy | frac_k2 | F1 | tokens | gain_vs_fixed | random_F1 | random_tokens |
| --- | --- | --- | --- | --- | --- | --- |
| estimator | 0.0 | 0.361 | 511.954 | 0.0 | 0.361 | 511.954 |
| estimator | 0.1 | 0.363 | 484.484 | 0.028 | 0.355 | 488.283 |
| estimator | 0.2 | 0.357 | 460.05 | 0.038 | 0.349 | 464.613 |
| estimator | 0.3 | 0.354 | 436.162 | 0.039 | 0.344 | 440.942 |
| estimator | 0.4 | 0.346 | 410.856 | 0.036 | 0.338 | 417.272 |
| estimator | 0.5 | 0.345 | 387.374 | 0.04 | 0.332 | 393.601 |
| estimator | 0.6 | 0.335 | 364.746 | 0.03 | 0.326 | 369.93 |
| estimator | 0.7 | 0.326 | 342.01 | 0.021 | 0.32 | 346.26 |
| estimator | 0.8 | 0.316 | 318.754 | 0.012 | 0.315 | 322.589 |
| estimator | 0.9 | 0.314 | 295.804 | 0.011 | 0.309 | 298.919 |
| estimator | 1.0 | 0.303 | 275.248 | 0.0 | 0.303 | 275.248 |

## 6. Claims to verify and discrepancies

| Supplied claim | Status | Evidence / exact qualification |
| --- | --- | --- |
| Held-out router F1 0.359 vs fixed k=8 0.363 | VERIFIED | `results/summary_table_heldout.csv`; current cache replay agrees (V-proposed). |
| Router tokens about 449 vs 512, 12.3% saved | VERIFIED | Exact means 448.738 vs 511.678, `results/summary_table_heldout.csv`; savings V-proposed. |
| 23.4% routed to k=2 | VERIFIED | 117 of 500 rows, `results/proposed_per_question_heldout.csv` (V-analysis), V-proposed. |
| Dev router F1 0.367 | VERIFIED | Mean 0.36678766467450674 from `results/proposed_per_question.csv` (V-analysis). |
| Latency 858 ms router vs 952 ms on 100 questions | VERIFIED | 858.3 vs 952.2 ms, `results/latency_summary.csv`; sample count V-analysis of `results/latency_raw.csv`. |
| Latency difference -94 ms, CI [-136,-56] | VERIFIED | V-analysis of `results/latency_raw.csv`, with full-precision values in the latency subsection. |
| Rule precision 73%, recall 84% | VERIFIED | Comparison detector: TP 85, FP 32, FN 16, TN 367; precision 72.64957264957265%, recall 84.15841584158416% (`results/proposed_per_question_heldout.csv`, V-analysis). This is type detection, not answer correctness. |
| Learned estimator AUC 0.593 | VERIFIED | V-ablation reproduced held-out AUC; original result not persisted in a dedicated results file. Dev OOF AUC is different, as described above. |
| ZIP built and fresh-installed in `/tmp/fresh` | NOT VERIFIED | No ZIP exists inside the inspected project root/tree (V-inventory). `scripts/package.py` targets the parent directory, which is outside the authorized inspection scope. Neither that archive nor `/tmp/fresh` was inspected. Archive size: not verified. |

### Discrepancies

No supplied numerical headline differs at its stated precision. The following readiness and interpretation discrepancies remain:

- `README.md` calls the result “same accuracy at lower cost.” The evidence supports “no statistically detected accuracy difference”; a CI containing zero does not prove equality.
- The request gives an exam date of **17 November 2026**, but the current client date is **22 November 2026** (instruction metadata / V-inventory date command). The stated exam date is already past. This audit cannot determine whether a resit, a historical handoff, or another date was intended.
- A ZIP and fresh install were described as completed, but neither is verified within the permitted project scope. `report/` and `slides/` are empty; external written deliverables are not verified.
- The initial shell cannot run the requested bare `python` command until the virtual environment is activated (V-env). This is an environment setup gap, not a missing project interpreter.
- A matching checksum and file modification ordering are weaker evidence than a committed, timestamped pre-evaluation freeze. No commit history exists (V-git).

## 7. What works and what was tested

- Unit tests pass: **9 passed in 0.14s** (V-test). Coverage includes normalization, EM, partial token F1, yes/no handling, support-title recall, a toy BM25 match, comparison cues, routing with fake components, and ranked-prefix consistency. It does not validate a full fresh model inference, train/test provenance, learned generalization or the browser callback.
- Held-out proposed evaluation and paired bootstrap completed using existing answers; cache coverage was complete (V-proposed, V-cache). Heavy baseline generation and the latency benchmark were not rerun.
- Gradio app imported, loaded model weights, completed warmup, started serving, and returned **HTTP 200**; subprocess was subsequently stopped (V-demo). Local endpoint: `http://127.0.0.1:7860` (V-demo). This verifies startup, not rendered browser behavior or a newly generated UI answer.
- Rehearsal examples were executed through the real pipeline with cached answers (V-examples), not inferred solely from CSV rows. No new answer-generation accuracy claim is made.
- Fresh install: **not verified**. No package installation, archive rebuild or external `/tmp/fresh` inspection performed. The existing environment's installed versions match the requirement pins, except that Torch reports its CPU build suffix (V-env).
- ZIP existence and size outside the project: **not verified**. The packaging source does not prove an archive was built. It excludes processed/raw data and model weights; a recipient needs data preparation and model availability before the demo can run. It also writes outside this root, so it was not run for this audit.

### Existing environment

Interpreter: **Python 3.12.3**, `.venv/bin/python` (V-env). Installed versions below are from `importlib.metadata.version` in that environment; pins were read from `requirements.txt` (V-source).

| Package | Installed version (V-env) |
| --- | --- |
| torch | 2.15.0+cpu |
| transformers | 5.23.0 |
| sentencepiece | 0.2.3 |
| datasets | 5.2.0 |
| rank_bm25 | 0.2.2 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.3 |
| tqdm | 4.70.1 |
| requests | 2.34.2 |
| gradio | 6.32.0 |
| pytest | 9.2.0 |

No `AGENTS.md` was found by the inspected project/parent search (V-inventory). No source edits, commit, push, baseline rerun, benchmark rerun or cache deletion was performed.

## 8. Known limitations and honest caveats

- Small generator, lexical BM25, narrow pooled benchmark corpus and a limited held-out evaluation: absolute answer scores remain low. This is not full Wikipedia retrieval, iterative multi-hop reasoning or an Adaptive-RAG reproduction.
- No statistically established accuracy improvement, equality or non-inferiority. The rule and learned estimator exploit a development-defined hypothesis; further cue changes after seeing held-out behavior would require a fresh evaluation set.
- Saturation is substantial: held-out fixed k=8 uses **511.678** mean tokens out of the configured **512** cap and truncates **99.6%** of prompts; mean fully assembled prompt is **1101.748** tokens, and only **4.636** document beginnings are inside the window (`results/baseline_per_question_heldout.csv`, V-analysis; cap V-source). At fixed k=4, **48.6%** truncate (same source). Large-k retrieval does not mean every retrieved paragraph reaches the model.
- Router retrieval recall **0.722** is higher than its context-window recall **0.646** (`results/summary_table_heldout.csv`). Document-start visibility is optimistic for evidence availability; supporting sentences may still be cut off. Title-based recall also cannot establish correct multi-hop reasoning.
- Savings against fixed k=4 are only **2.8%** in prompt tokens (V-proposed); its latency comparison CI includes zero (V-analysis). The strongest cost comparison is against the saturated large-k reference.
- All policies still rank the same maximum retrieval list before slicing. This is context selection rather than a demonstrated reduction in retrieval-index work.
- Cache keys contain question ID and document titles, but omit question text, paragraph text, model/version, prompt and token settings. Configuration changes can silently reuse stale answers. Same-title distinct paragraphs can collide. In the demo, unseen questions share the ID `demo`; different free-text questions retrieving identical title lists may reuse an incorrect cached answer. This is a code-inspection finding (V-source), not a reproduced UI failure.
- Repeated demo submissions can reuse in-memory answers and old generation times, so displayed latency is not a reliable fresh benchmark. Do not claim every button press measures new inference.
- The app's sample dropdown includes only the first **30** held-out questions (`app/demo.py`, V-source). The selected failure example is outside that range and must be pasted manually (V-examples).
- No immutable experiment provenance, saved learned model, held-out ablation output file, fresh-install evidence, in-scope report or in-scope slides was found. File mtimes and an uncommitted checksum cannot substitute for an auditable experiment history.
- The historical benchmark is a single machine measurement with fixed system order; it does not establish hardware-independent speedups. No new measurement of hardware specifications or historical CPU contention was made.

## 9. Deliverables checklist

“Not done / not verified” means not confirmed from the permitted view, not proof an external artifact does not exist.

| Deliverable | Status | Visible evidence |
| --- | --- | --- |
| README | Done | `README.md` exists; includes setup, commands, attribution and caveats. Accuracy-equality wording needs correction later. |
| Requirements | Done | `requirements.txt` exists; pins align with installed environment (V-env). Fresh install remains untested here. |
| Status handoff | Done | `PROJECT_STATUS.md`, this document. |
| ZIP | Not done / not verified | No in-scope ZIP. Packager targets parent; external existence and byte size unverified. |
| Report, described as a Claude Doc | Not done / not verified | `report/` is empty. External document not supplied or accessed. |
| `adaptive-topk-rag-slides.pptx` | Not done / not verified | `slides/` is empty; no in-scope presentation found. External deck not inspected. |
| Student name and roll number | Not done / not verified | No name/roll placeholder found in inspected README/app/report/slides search (V-inventory). No student details supplied; cannot confirm external placeholders are filled. |
| Version-control snapshot | Not done | Repository exists but has no commits; project content is untracked (V-git). |
| Demo startup | Done | V-demo verified serving and clean shutdown; browser answer interaction remains untested. |

## 10. LIVE PRESENTATION PLAN

### Spoken explanation outline (requested two-minute format)

- **Problem:** Fixed retrieval depth spends the same context budget on every question, even though some questions may need less evidence.
- **Idea:** Borrow the general effort-adaptation idea attributed to Adaptive-RAG. This implementation adapts the amount of retrieved context using a transparent text rule.
- **What was built:** A pooled HotpotQA paragraph index, BM25 retrieval, FLAN-T5 answer generation, a fixed-depth comparison, the rule router, paired evaluation, a clean latency benchmark and a Gradio interface. A small learned routing estimator is an ablation rather than the deployed method.
- **Finding:** Read the held-out result and cost figures directly from the held-out and latency tables above. Say that there was no statistically detected F1 difference from the large-context reference, with lower prompt cost and lower benchmark latency on this sample.
- **Boundary:** This is neither a reproduction of the cited paper nor evidence of improved accuracy or general-purpose multi-hop reasoning. Explain the narrow corpus and truncation before showing a success and a rule error.

### Exact command sequence and observed expected output

Start from this project root. Use the existing environment; the initial shell had no bare `python` (V-env).

```bash
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS='-p no:cacheprovider'
pytest -q
python scripts/run_proposed.py --data data/processed/heldout.json --tag heldout
python app/demo.py
```

The first command's observed result using the equivalent explicit environment command was (V-test; elapsed time will vary):

```text
.........                                                                [100%]
9 passed in 0.14s
```

The standard proposed command **rewrites** `results/proposed_per_question_heldout.csv` and can append cache entries on a cache miss. This audit preserved files by running its script body with CSV writes suppressed. After model-loading/progress output, the substantive observed output was (V-proposed; the `gen_ms` value is historical cached time):

```text
rule_router on data/processed/heldout.json: routed to k=2: 23.4%
  F1=0.359  EM=0.280  tokens=449  ctx_recall=0.646  gen_ms=862
  F1 router minus k=8: -0.004  [-0.020, +0.012]
  EM router minus k=8: -0.006  [-0.022, +0.008]
  tokens vs k=8: +12.3% saved
  F1 router minus k=5: +0.011  [-0.008, +0.030]
  EM router minus k=5: +0.002  [-0.016, +0.020]
  tokens vs k=5: +9.8% saved
  F1 router minus k=4: +0.020  [-0.002, +0.041]
  EM router minus k=4: +0.006  [-0.014, +0.026]
  tokens vs k=4: +2.8% saved

F1 by gold type (analysis only):
             mean  count
type
bridge      0.321    399
comparison  0.512    101
```

For a presentation that must preserve results, substitute the same read-only wrapper used in V-proposed:

```bash
python - <<'PYRUN'
import runpy, sys
import pandas as pd
pd.DataFrame.to_csv = lambda self, path, *a, **kw: print('WRITE SUPPRESSED:', path)
sys.argv = ['scripts/run_proposed.py', '--data', 'data/processed/heldout.json', '--tag', 'heldout']
runpy.run_path('scripts/run_proposed.py', run_name='__main__')
PYRUN
```

This wrapper suppresses CSV writes, not possible cache writes; complete current routed cache coverage was separately verified (V-cache). Keep the model/config/data fixed.

App verification observed weight-loading progress and the bounded harness reported (V-demo):

```text
HTTP_STATUS 200
APP_READY True exit_before_stop None
```

The harness messages are verification output, not literal Gradio log lines. Open `http://127.0.0.1:7860` after launch (V-demo); the exact startup log was buffered in the first successful probe and is not claimed verbatim here. The app remains running during the presentation; stop with Ctrl-C afterwards. Startup currently works with cached model weights, but a fresh environment may require downloads.

### Candidate questions actually run through the pipeline

All values in this table come from V-examples using held-out JSON records and `AdaptiveRAG.run`; answer/token records were cache hits in `results/cache.jsonl`. Gold answer and question text were read in that same command. These are rehearsal selections, not an unbiased sample or fresh-inference validation.

| Role and held-out ID | Exact question | Routed k | Router answer | Gold answer | Prompt tokens | Presentation behavior |
| --- | --- | --- | --- | --- | --- | --- |
| Comparison success; `5ae0432a55429924de1b7081` | Were Rosario Castellanos and Lucy Maud Montgomery both authors? | 2 | yes | yes | 242 | Available in initial dropdown; fixed reference also answers yes (V-examples). |
| Bridge success; `5ab43b9d5542990594ba9bc3` | Who was the famous aviator that died in California while testing a jet aircraft? | 8 | Richard Ira Bong | Richard Ira Bong | 512 | Available in initial dropdown; fixed reference returns the same answer (V-examples). Correctness alone does not prove multi-hop reasoning. |
| Known rule mistake / failure; `5a7cb9b95542990527d55515` | What is the year of the event that occured first, Making Today a Perfect Day was produced, or Frozen was produced? | 2 | 2015 | 2013 | 256 | Gold type is bridge; literal “or” triggers small k. Fixed reference answers 2013. Paste manually; outside initial dropdown (V-examples). |

The failure example is deliberately shown as a failure. It demonstrates that a surface cue can remove useful context. The correctly answered bridge question is sensible for a live run but does not independently demonstrate retrieval-dependent multi-hop reasoning.

### Backup plan if the app or model download fails

Show the stored results without importing Transformers or downloading data:

```bash
cat results/summary_table_heldout.csv
cat results/latency_summary.csv
cat results/rule_frozen.sha256
sha256sum src/complexity.py
```

These files were read during this audit; their values and checksum are transcribed above (V-analysis, V-freeze). Run the tests to demonstrate deterministic local logic even if model loading is unavailable. A fully cached proposed evaluation still initializes the model and performs warmup, so it is **not** a model-free fallback.

Prepare screenshots before presentation: the held-out F1/token plot, by-type plot, clean latency CSV/table, passing test output, successful app comparison and clearly labeled failure example. The PNGs already exist, but screenshots of UI/results were not created in this audit. Do not present the cached generation-time plot as clean latency evidence. Keep the processed data, cache and already downloaded model available; the ZIP excludes processed data and weights.

### Likely examiner questions and grounded answers

| Question | Honest answer |
| --- | --- |
| What is original here? | The scoped implementation and evaluation of a text rule for context depth on this corpus. The general complexity-adaptive effort idea is attributed to Adaptive-RAG in README. No claim to reproducing its reported systems/results. |
| Did accuracy improve? | No statistically established improvement. Router F1 0.359 versus fixed 0.363; paired difference -0.004 with CI [-0.020,+0.012] (`results/summary_table_heldout.csv`, V-proposed). |
| What was achieved? | Mean prompt tokens 448.738 vs 511.678 (`results/summary_table_heldout.csv`), and clean benchmark means 858.3 vs 952.2 ms (`results/latency_summary.csv`). The benefit is a measured cost tradeoff in this setup. |
| Why those routing depths? | They are a dev-defined heuristic tested on held-out. Comparisons may fit in a small context; bridge questions often benefit from more context. Gold type is never an inference input (`RuleRouter.choose`, V-source). |
| Why not always use a moderate fixed depth? | It is a strong comparison: savings vs k=4 are only 2.8% and the latency difference is not significant (V-proposed, V-analysis). Router accuracy superiority over it is also not established. |
| What does the rule get wrong? | Held-out type confusion has 32 bridge false alarms and 16 missed comparisons (`results/proposed_per_question_heldout.csv`, V-analysis). The rehearsed year question shows an answer damaged by a small-context decision. |
| Is the learned router better? | Observed learned F1 0.370 vs rule 0.359, but rule-minus-learned CI [-0.024,+0.001] includes zero (V-ablation). The learned artifact/threshold is not packaged for deployment. |
| Does more retrieval mean more usable evidence? | No. The cap is 512 tokens (V-source), and k=8 truncates 99.6% of held-out prompts (`results/baseline_per_question_heldout.csv`, V-analysis). Distinguish retrieval recall from context recall. |
| Is it leaking gold labels? | The deployed rule uses only question text. Gold labels/answers are used for evaluation and the learned training target. Corpora are built from each subset's provided paragraphs; this is a constrained distractor experiment, not unrestricted retrieval. |
| How reproducible is it? | Data, source, pins, cache and result files exist, and tests/startup work locally. There are no commits; fresh installation, external ZIP/report/slides and immutable freeze provenance remain unverified. |
| Are the UI milliseconds the latency experiment? | No. The headline latency is from the separate repeated uncached benchmark files. UI repeats can return cached answers and timings (V-source). |

## 11. Open issues / recommended next steps

Ordered by priority; these are recommendations, not changes performed during this audit.

- **Presentation readiness:** resolve the past exam date, locate and inspect the parent ZIP/external report/deck with explicit scope, fill student identity, and rehearse the browser callback and exact questions. Startup alone is not a complete live demo test.
- **Demo/cache correctness:** include question text, document content and generator/prompt/settings identity in cache keys; avoid reusing the generic free-text ID without question identity. Show cache-hit status and do not display historical generation time as fresh measurement.
- **Portable delivery:** verify an actual fresh installation and archive size/content, make data/model availability explicit, and prepare a no-model CSV fallback. Do not rerun expensive evaluations merely to create evidence already stored.
- **Provenance:** create a reviewed version-control snapshot when separately authorized; save exact environment/hardware/run metadata, data fingerprints and full rule/policy configuration, and persist ablation/type-analysis outputs. No commit was made here.
- **Reporting:** replace accuracy-equality phrasing with the CI-based conclusion, distinguish title recall from truncated-context evidence, and keep clean benchmark timing separate from cached columns.
- **Scientific extension:** predefine a fresh untouched evaluation before altering the rule; compare with moderate fixed depths and repeat latency under controlled idle conditions. Investigate whether truncation-aware context packing changes the tradeoff before expanding model/retriever scope.
