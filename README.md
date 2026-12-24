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

Tested with **Python 3.12.3** on Linux (i7-13620H, 16 GB RAM, no GPU).
Run all commands below from the project root, `adaptive-topk-rag/`.

Required libraries and exact versions are in [requirements.txt](requirements.txt):
PyTorch (CPU), Transformers, SentencePiece, Datasets, rank_bm25, NumPy, pandas,
scikit-learn, Matplotlib, PyYAML, tqdm, Requests, Gradio and pytest.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv`
and activate it with `.venv\Scripts\Activate.ps1`, then use the same pip commands.

The pretrained `google/flan-t5-base` tokenizer and model download automatically
from Hugging Face on first inference (~1 GB). Internet access is needed for the
initial model and dataset downloads; subsequent runs can reuse local caches.

## Test

```bash
python -m pytest -q
```

Tests use small fixtures and fake components; no language-model download or
training is needed. On 2026-11-25, the existing environment passed **37 tests**
and `python -m pip check` reported no broken requirements. This checks the
installed environment, rather than a fresh dependency installation.

## Data download and placement

The project uses HotpotQA (`hotpotqa/hotpot_qa`), distractor setting, validation
split. With the default configuration, development and held-out subsets each
contain 500 questions from disjoint slices of the same seed-42 shuffle.

If the processed JSON files are already present, use them directly. Otherwise:

```bash
python data/prepare_hotpotqa.py              # -> data/processed/subset.json (dev)
python data/prepare_hotpotqa.py --heldout    # -> data/processed/heldout.json
```

For a copied project, place the existing processed files at those same paths.
Each file is a JSON list with `id`, `question`, `answer`, `type`, `level`,
`gold_titles` and `paragraphs`; each paragraph has `title` and `text` fields.
Keep the supplied splits when using existing result tables or frozen policies.
The preparation commands write the output JSON files at the paths above.

The dataset preparation script downloads through Hugging Face; no manual raw
file placement is required. The retriever pools each subset's paragraphs into
its own corpus (~4,900 paragraphs). Settings are in `configs/default.yaml`.
The packaging script excludes processed data, so a packaged copy needs these
JSON files copied in or regenerated with the commands above.

## Main entry points

After setup and data preparation, choose a demo:

```bash
# Multi-depth adaptive router v2, using the supplied frozen settings
python scripts/live_compare.py --router v2

# Original v1 rule router in the terminal
python scripts/live_compare.py

# Original v1 rule router in a Gradio web interface
python app/demo.py
```

The v2 terminal demo is the entry point for the updated multi-depth results.
It requires `results/router_v2_frozen.json` with completed coverage calibration
and matching router source. The supplied artifact already contains these settings;
normal demo use does not require rerunning tuning or held-out evaluation.
Both demos use `data/processed/heldout.json`. Gradio prints the local URL to open.

## Training and tuning

The generator is pretrained and is not trained or fine-tuned in this project.
The v1 rule router has no training step. The learned ablation fits a small
logistic-regression estimator; v2 selects routing parameters on development data.

After producing the baseline tables in the experiment workflow below:

```bash
# Fit and evaluate dev out-of-fold logistic-regression estimators
python scripts/run_complexity_cv.py

# Fit the learned estimator on dev and evaluate on held-out
python scripts/run_ablation.py
```

These scripts use saved baseline answers; they do not fine-tune FLAN-T5 or save
a deployable learned estimator. The ablation requires both dev and held-out
baseline tables. The separate v2 preparation commands and prerequisites are
listed in the Router v2 section below.

## Experiment workflow (v1 baselines and evaluation)

These commands reproduce experiment outputs; they are not required just to run
the demo with the supplied data and frozen v2 policy. They write result files,
and uncached inference can take substantial CPU time.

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
Baseline and proposed evaluation answers are cached in `results/cache.jsonl`,
keyed by question ID and exact ranked document titles, so later evaluations can reuse
answers. The live demos and clean benchmark generate fresh answers. Historical
cache timings are not used for the latency claim; `benchmark_latency.py` is the
source of that benchmark.

## System description
- **Retriever:** BM25 (`rank_bm25`), title + text indexed. Same for both systems.
- **Generator:** `google/flan-t5-base`, same prompt, greedy decoding, 512-token input window.
- **Baseline:** fixed top-k.
- **Proposed v1 (frozen headline):** `RuleRouter` in `src/pipeline.py`. A text-only rule (`looks_comparison` in
  `src/complexity.py`: " or ", yes/no openers, cue words such as "both", "older", "than") sends
  comparison-like questions to k=2 and all others to k=8. HotpotQA's `type`/`level` labels are never
  used as inputs. The rule was fixed (see `results/rule_frozen.sha256`) before the held-out run.
- **Ablation:** a logistic-regression estimator on text and BM25-score features, trained on the dev
  subset, evaluated on the held-out subset.

## UML diagrams

GitHub renders these Mermaid diagrams directly. They describe the implemented
pipeline and routers in `src/`, including the exploratory v2 extension.

### Class diagram

`RetrievalPolicy` represents the shared `choose(question, docs)` interface;
it is a conceptual interface, not a declared Python base class.

```mermaid
classDiagram
    class AdaptiveRAG {
        +run(q) dict
    }
    class BM25Retriever {
        +rank(question, k) list
    }
    class Generator {
        +answer(qid, question, docs) dict
        +docs_in_window(question, docs) int
    }
    class RetrievalPolicy {
        <<interface>>
        +choose(question, docs) int
    }
    class FixedK {
        +k
        +choose(question, docs) int
    }
    class RuleRouter {
        +k_simple
        +k_complex
        +choose(question, docs) int
    }
    class ScoreCutoffRouter {
        +tau
        +grid
        +choose(question, docs) int
    }
    class HybridRouter {
        +k_cap_comparison
        +choose(question, docs) int
    }
    class ObservedV2Policy {
        +threshold
        +last_diagnostics
        +choose(question, docs) int
    }
    AdaptiveRAG --> BM25Retriever : retrieves with
    AdaptiveRAG --> Generator : generates with
    AdaptiveRAG --> RetrievalPolicy : selects depth with
    RetrievalPolicy <|.. FixedK
    RetrievalPolicy <|.. RuleRouter
    RetrievalPolicy <|.. ScoreCutoffRouter
    RetrievalPolicy <|.. ObservedV2Policy
    ScoreCutoffRouter <|-- HybridRouter
    ObservedV2Policy --> ScoreCutoffRouter : wraps score or hybrid policy
```

### Question-answering sequence

The default pipeline ranks up to eight documents before selecting k. Routing
selects the context depth without rerunning retrieval.

```mermaid
sequenceDiagram
    actor Caller as Demo or evaluation script
    participant RAG as AdaptiveRAG
    participant Retriever as BM25Retriever
    participant Policy as Selected policy
    participant Gen as Generator
    participant Model as FLAN-T5-base
    Caller->>RAG: run(q)
    RAG->>Retriever: rank(question, kmax)
    Retriever-->>RAG: Ranked documents with scores
    RAG->>Policy: choose(question, ranked)
    Policy-->>RAG: Selected k
    Note over RAG: docs = ranked[:k]
    RAG->>Gen: answer(qid, question, docs)
    alt Answer exists in cache
        Gen-->>RAG: Cached answer and metadata
    else Cache miss
        Note over Gen: Build and tokenize prompt (default cap: 512 tokens)
        Gen->>Model: Generate with greedy decoding
        Model-->>Gen: Output tokens
        Note over Gen: Decode, record metadata and cache answer
        Gen-->>RAG: Answer and generation metadata
    end
    RAG-->>Caller: Answer, k, titles and timing metadata
```

Live demos generate fresh answers; evaluation can reuse the persistent cache.

### Router v2 activity diagram

V1 uses text cues to choose k=2 or k=8. V2 uses relative BM25 scores with
an optional comparison cap. This activity diagram describes v2 inference;
its parameters are loaded from the frozen artifact rather than fitted live.

```mermaid
flowchart TD
    Start([Question and ranked documents]) --> Check{Documents exist and top score is positive?}
    Check -- No --> One[Set k = 1]
    Check -- Yes --> Count[Count scores at least tau times the top score]
    Count --> Grid[Choose largest allowed k no greater than max of 1 and count]
    One --> Hybrid{Hybrid policy?}
    Grid --> Hybrid
    Hybrid -- Yes --> Compare{Comparison-like question?}
    Compare -- Yes --> Cap[Cap k at k_cap_comparison]
    Compare -- No --> Selected[Keep selected k]
    Hybrid -- No --> Selected
    Cap --> Live{Live diagnostics wrapper?}
    Selected --> Live
    Live -- Yes --> Warn[Record top scores and weak-evidence warning]
    Live -- No --> Done([Return k])
    Warn --> Done
```

Allowed v2 depths are **{1, 2, 3, 4, 5, 8}**. The live weak-evidence warning
does not change k or suppress generation.

## Results (frozen v1; held-out subset, 500 questions)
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
- No accuracy improvement is established: the F1 difference from fixed k=8 is
  -0.004 (95% CI [-0.020, +0.012]), with lower prompt-token use.
- Gains over fixed k=4 and k=5 seen on the dev subset did not hold on the held-out subset.
- Absolute scores are low because flan-t5-base is a small generator.

## Limitations
- Single run on 500 held-out questions; one CPU laptop; one generator and one retriever.
- Fixed k above about 4 fills the 512-token window, so large k is cost-saturated; savings are
  measured against that regime.
- The rule has errors (about 73% precision and 84% recall for comparison questions on held-out);
  extending its cue list is untested and would need a fresh split.

## Folder structure

```text
README.md                     setup, data, tests, experiments and demo commands
requirements.txt              pinned dependencies, including CPU PyTorch
configs/default.yaml          dataset, model and fixed-k settings
data/prepare_hotpotqa.py       dataset download and subset preparation
data/processed/                dev and held-out JSON files
src/                          retrieval, generation, metrics and v1/v2 routers
scripts/live_compare.py       terminal demo; --router v2 selects multi-depth routing
scripts/                      evaluation, tuning, analysis, plots and packaging
app/demo.py                   Gradio demo for the v1 rule router
tests/                        unit tests
results/                      tables, plots, answer cache and frozen v2 settings
results/router_v2_report.md    exploratory v2 report and live observations
report/figures/               report diagrams
PROJECT_STATUS.md             historical audit of the earlier v1 snapshot
```

`PROJECT_STATUS.md` records an earlier state, including its then-current test
count and file inventory. Use this README for current setup and entry points,
and `results/router_v2_report.md` for the v2 results.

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

## Router v2 (exploratory extension)

V1 remains the frozen headline result. V2 selects from the existing fixed-k grid
k ∈ {1, 2, 3, 4, 5, 8} using relative BM25 scores, optionally capped for
comparison-like questions.
Its parameters were tuned on dev only, then frozen with the router source SHA-256.
Five-fold dev cross-validation repeats policy selection on training folds only;
the retrieval corpus still includes all dev paragraphs, as in the original protocol.
The held-out evaluation is run once and is explicitly exploratory because that
set was inspected during earlier analyses. V2 does not establish a new untouched test.

For normal use with the supplied frozen artifact:

```bash
python scripts/live_compare.py --router v2
```

For a fresh experiment copy without an existing v2 freeze or run ledger, the
one-time preparation order is below. First prepare both datasets and produce
both fixed-k baseline tables, the dev proposed table and `results/cache.jsonl`
using the experiment workflow above.

```bash
python scripts/tune_router_v2.py    # select dev routing parameters and freeze
python scripts/coverage_check.py   # calibrate dev warning; score coverage diagnostics
python scripts/eval_router_v2.py   # evaluate cached held-out answers once
```

These preparation commands never load a language model. Tuning and evaluation
read stored answers; coverage calibration may download HotpotQA for external
samples. Their outputs use v2-specific filenames. Tuning and coverage refuse to
refit an existing freeze; held-out evaluation has an exclusive run ledger and
refuses a second invocation. Those artifacts already exist in this project:
read the saved outputs instead of rerunning preparation. The source checksum
in the freeze is validated when loading the policy.

The live command uses fresh inference and displays chosen k, the top retrieval
scores and a dev-calibrated weak-evidence warning. It is not part of the cached
accuracy evaluation. With no `--router` flag the original rule demo is unchanged.
A weak-evidence warning does not change k or suppress an answer; no warning does
not establish that the answer is correct. The coverage check uses disjoint external
HotpotQA-style questions whose gold supporting titles are absent from the tested
corpus. It does not validate detection of totally unrelated questions, and excluding
shared support titles makes the negatives artificially selected. Its logistic model
is a diagnostic; the live warning uses the frozen raw top-score threshold.

### Updated observation: adaptive routing beyond k=2 and k=8

The two-depth restriction belongs to the v1 rule, rather than a finding that only
k=2 and k=8 work. V2 supports multiple retrieval depths. In the cached 500-question
exploratory evaluation it selected k=3 once, k=4 four times and k=5 five times,
alongside k=2 (118 questions) and k=8 (372 questions); it selected no k=1 there.

The additional user-supplied live examples demonstrate k=1 and k=4 selections
with answers matching fixed k=8, alongside k=2 and k=8 selections:

| Live question | Selected k | Prompt tokens, fixed k=8 → v2 | Answer agreement |
| --- | --- | --- | --- |
| When was the 1974 aluminum cent proposed? | 1 | 512 → 343 | Match |
| How many 1974 aluminum cents were struck? | 2 | 512 → 512 | Match |
| Who won the Sammy Baugh Trophy in the 1977 Stanford Cardinals football team? | 4 | 512 → 493 | Match |
| Did the Nova Scotia Voyageurs win the 1976 Calder Cup? | 2 | 512 → 434 | Match |
| Which NHL team was the parent club of the team that won the 1976 Calder Cup? | 8 | 512 → 512 | Match |

Across these five examples, v2 selected 17 documents versus 40 for fixed k=8
(**57.5% fewer**) and used 2,294 versus 2,560 prompt tokens (**10.4% fewer**),
with baseline answer agreement in 5/5 cases. The 512-token input cap limits how
much a reduction in selected documents reduces actual prompt tokens.

These observations demonstrate adaptive selection beyond the original two-depth
rule, including baseline answer agreement at k=1 and k=4 in the live examples.
They do not establish correctness against reference answers or that every depth
improves accuracy. The live output labels the different-k timing gaps as within
noise; it establishes no reliable latency improvement. These selected examples
are exploratory and do not change the frozen v1 results or the cached v2 metrics.

Sources: [additional live output](results/live_compare_v2_additional_examples.txt),
[cached v2 summary](results/router_v2_heldout_summary.csv), and
[detailed v2 report](results/router_v2_report.md).
