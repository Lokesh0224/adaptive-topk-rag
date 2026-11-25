EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

# Router v2 run report

For the original v2 run, no baseline or latency benchmark was rerun. All dev and held-out accuracy records were looked up in the original baseline CSVs and verified against exact ranked-title keys in the original JSONL cache. No missing records occurred. That run generated answers only for the four live comparisons and startup warmup. The additional user-supplied live output below was incorporated later; no inference or evaluation was rerun for this documentation update.

## Dev-only selection

Source: results/router_v2_dev_sweep.csv. Candidate selection maximized dev F1 subject to the v1 dev mean-token budget; ties prefer fewer tokens, then candidate order. The following are the best five budget-eligible candidates.

| mean_k | f1 | em | tokens | count_k1 | count_k2 | count_k3 | count_k4 | count_k5 | count_k8 | family | tau | k_cap_comparison | gap_fixed_frontier | random_fraction_k2 | gap_random_mix | within_v1_budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6.498 | 0.36678766467450674 | 0.298 | 452.152 | 0 | 114 | 1 | 5 | 14 | 366 | hybrid | 0.3 | 2.0 | 0.049805231169258 | 0.25264251856733677 | 0.020352040451308007 | True |
| 6.276 | 0.36278766467450674 | 0.294 | 448.272 | 1 | 115 | 10 | 10 | 25 | 339 | hybrid | 0.35 | 2.0 | 0.046469080488105496 | 0.269034160519801 | 0.01730422094532924 | True |
| 5.916 | 0.35878766467450673 | 0.29 | 440.942 | 3 | 123 | 19 | 8 | 52 | 295 | hybrid | 0.4 | 2.0 | 0.043723208196134344 | 0.3000008449299975 | 0.015103056775529033 | True |
| 5.756 | 0.35795036308720524 | 0.292 | 449.104 | 14 | 20 | 131 | 12 | 67 | 256 | hybrid | 0.45 | 3.0 | 0.041489427706659365 | 0.26551925172999424 | 0.0122627404479696 | True |
| 5.536 | 0.3562448075316496 | 0.288 | 426.02 | 14 | 130 | 21 | 12 | 67 | 256 | hybrid | 0.45 | 2.0 | 0.04373343340787561 | 0.363041072047181 | 0.016222168017152483 | True |

Chosen parameters (results/router_v2_frozen.json):

```json
{
  "family": "hybrid",
  "tau": 0.3,
  "grid": [
    1,
    2,
    3,
    4,
    5,
    8
  ],
  "k_cap_comparison": 2
}
```

Five-fold pooled validation (results/router_v2_frozen.json):

```json
{
  "mean_k": 6.458,
  "f1": 0.36278766467450674,
  "em": 0.294,
  "tokens": 451.002,
  "count_k1": 0,
  "count_k2": 114,
  "count_k3": 4,
  "count_k4": 7,
  "count_k5": 13,
  "count_k8": 362
}
```

Per-fold selections (results/router_v2_dev_cv.csv):

| fold | family | tau | grid | k_cap_comparison | train_v1_budget | mean_k | f1 | em | tokens | count_k1 | count_k2 | count_k3 | count_k4 | count_k5 | count_k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | hybrid | 0.3 | [1, 2, 3, 4, 5, 8] | 2 | 455.2475 | 6.33 | 0.411015873015873 | 0.34 | 440.66 | 0 | 25 | 0 | 2 | 3 | 70 |
| 2 | hybrid | 0.3 | [1, 2, 3, 4, 5, 8] | 2 | 451.8625 | 6.63 | 0.33544505494505494 | 0.28 | 455.52 | 0 | 21 | 1 | 0 | 2 | 76 |
| 3 | hybrid | 0.3 | [1, 2, 3, 4, 5, 8] | 2 | 448.71 | 6.72 | 0.3757103174603174 | 0.3 | 468.96 | 0 | 18 | 0 | 2 | 4 | 76 |
| 4 | hybrid | 0.35 | [1, 2, 3, 4, 5, 8] | 2 | 452.34 | 6.29 | 0.30701921470342525 | 0.24 | 448.63 | 0 | 24 | 3 | 3 | 0 | 70 |
| 5 | hybrid | 0.3 | [1, 2, 3, 4, 5, 8] | 2 | 455.64 | 6.32 | 0.3847478632478632 | 0.31 | 441.24 | 0 | 26 | 0 | 0 | 4 | 70 |

CV splits the dev questions for parameter selection; it uses the existing common dev retrieval corpus and cached answers, not independently rebuilt fold corpora. It estimates selection generalization, not a new independent dataset result.

## Single held-out evaluation

EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

| mean_k | f1 | em | tokens | count_k1 | count_k2 | count_k3 | count_k4 | count_k5 | count_k8 | share_tokens_saved_vs_k8 | random_fraction_k2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6.512 | 0.3594448179271709 | 0.28 | 447.652 | 0 | 118 | 1 | 4 | 5 | 372 | 0.1251294759594902 | 0.26556226565351565 |

Source: results/router_v2_heldout_intervals.csv. Paired percentile bootstrap, 10000 resamples, seed 42, 2.5/97.5 percentiles. Differences are v2 minus reference. Token intervals describe lower input use, not latency. Random mixing is matched to aggregate token budget; its weight is held fixed during bootstrapping.

| reference | metric | difference | ci_low | ci_high | interpretation |
| --- | --- | --- | --- | --- | --- |
| fixed_k8 | f1 | -0.00400952380952381 | -0.020400238095238096 | 0.01178119047619047 | no clear difference |
| fixed_k8 | em | -0.006 | -0.022 | 0.008 | no clear difference |
| fixed_k8 | tokens_used | -64.026 | -74.8061 | -53.79595 | lower |
| fixed_k4 | f1 | 0.01988095238095238 | -0.00201904761904762 | 0.041425476190476165 | no clear difference |
| fixed_k4 | em | 0.006 | -0.014 | 0.026 | no clear difference |
| fixed_k4 | tokens_used | -13.894 | -24.7821 | -3.4679500000000005 | lower |
| v1 | f1 | 0.0 | 0.0 | 0.0 | no clear difference |
| v1 | em | 0.0 | 0.0 | 0.0 | no clear difference |
| v1 | tokens_used | -1.086 | -2.73805 | -0.034 | lower |
| random_k2_k8 | f1 | 0.009614241945907346 | -0.004367047803127614 | 0.023364417920069783 | no clear difference |
| random_k2_k8 | em | 0.006746988751368755 | -0.006315260311245309 | 0.019527109533132032 | no clear difference |
| random_k2_k8 | tokens_used | 3.728928277269006e-14 | -10.298993389355239 | 9.785336978216181 | no clear difference |

No clear F1 or EM difference from fixed k=8, fixed k=4, v1, or expected random mixing. V2 has identical per-question F1 and EM to v1. It uses slightly fewer tokens. This does not establish an accuracy improvement.

By gold type, analysis only (results/router_v2_heldout_by_type.csv):

| type | n | f1 | em | tokens |
| --- | --- | --- | --- | --- |
| bridge | 399 | 0.3207124955245256 | 0.24060150375939848 | 491.0 |
| comparison | 101 | 0.5124566658346507 | 0.43564356435643564 | 276.4059405940594 |

The cached evaluation demonstrates selections beyond the v1 two-depth rule: k=3 on 1 question, k=4 on 4 questions and k=5 on 5 questions. Most selections remain k=2 or k=8 (490/500 questions). No question in this cached evaluation selected k=1; the additional live examples below demonstrate a k=1 selection separately. The selected tau is the lower edge of the predefined sweep. It was not extended or retuned after inspection.

## Coverage diagnostics

EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

| split | n_in_corpus | n_external | auc_top1 | auc_logistic | weak_threshold_top1 | false_flag_in_corpus | flag_rate_external |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 500 | 500 | 0.919608 | 0.9265119999999999 | 23.679139120315803 | 0.104 | 0.782 |
| heldout | 500 | 500 | 0.9248259999999999 | 0.92874 | 23.679139120315803 | 0.134 | 0.818 |

External questions are HotpotQA-style with supporting titles absent from the tested corpus; this does not establish detection of totally unrelated questions. In-corpus does not guarantee answerability. Gold-title filtering makes this an artificial, selected-negative coverage test.

Threshold selection and logistic training used dev corpus plus dev external questions only. Router parameters were frozen before held-out data access. Coverage used held-out IDs only for external-sample exclusion before coverage calibration; the threshold and logistic model were saved before held-out retrieval/scoring. External samples are disjoint, and gold support titles are absent from their respective retrieval corpora. Sample IDs and overlap checks are saved in results/coverage_samples_v2.json. Dev diagnostics are fit-set estimates, not cross-validated coverage estimates. The live flag uses the raw-score threshold, not logistic probabilities.

## Actual live output

EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

Three repeats per system, interleaved baseline/proposed. Warmup and inference used the same existing model, retriever and prompt. Full-pipeline wall time includes accounting, so it is not identical in definition to the older benchmark component-sum total. These timings are a short live demonstration, not a new controlled benchmark.

```text
EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result
Corpus: 500 held-out questions; 4897 pooled paragraphs.
Answers are only meaningful for topics covered by this corpus.
Warming up both pipelines with fresh full-length generations...
Ready: 3 interleaved repeats per system; no answer reuse. Total is wall time including bookkeeping; stage medians need not sum to it.
Type q or two consecutive empty lines to exit; maximum 300 characters.

Question> EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

Question: Were Rosario Castellanos and Lucy Maud Montgomery both authors?
Router decision: v2 score-based selection -> k=2
Top-3 retrieval scores: 28.740890, 24.809726, 22.932766
Weak-evidence flag: False (dev-calibrated warning; not proof of coverage/absence)
                         baseline (fixed k=8)                   proposed (router)
documents used           8                                      2
docs starting in window  5                                      2
prompt tokens            512                                    242
median retrieval ms      6.705                                  6.319
median routing ms        0.002                                  0.044
median generation ms     500.664                                248.090
median total ms          512.012                                255.478
total min..max ms        504.928..700.175                       253.667..340.340
answer                   yes                                    yes
answers match
Difference: proposed is 256.5 ms (50.1%) faster; tokens saved 52.7%. Gap exceeds observed spreads (descriptive check, not a significance test).
Proposed retrieved document titles:
  1. Lucy Maud Montgomery
  2. Emily's Quest

Question> EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

Question: Who was the famous aviator that died in California while testing a jet aircraft?
Router decision: v2 score-based selection -> k=8
Top-3 retrieval scores: 28.188620, 26.657082, 22.757723
Weak-evidence flag: False (dev-calibrated warning; not proof of coverage/absence)
                         baseline (fixed k=8)                   proposed (router)
documents used           8                                      8
docs starting in window  4                                      4
prompt tokens            512                                    512
median retrieval ms      12.362                                 12.621
median routing ms        0.003                                  0.082
median generation ms     1130.126                               1152.979
median total ms          1152.799                               1177.583
total min..max ms        1137.681..1185.335                     1148.561..1230.076
answer                   Richard Ira Bong                       Richard Ira Bong
answers match
Router chose the same k as the baseline for this question, so no saving is expected; any small time difference is measurement noise.
Observed median gap: 24.8 ms (2.1%; proposed slower); tokens saved 0.0%. No routing speedup claimed.
Proposed retrieved document titles:
  1. Richard Bong
  2. Samoan Clipper
  3. Aviator call sign
  4. Mark Serrurier
  5. Zip fuel
  6. John Hoskins (officer)
  7. Air New Zealand fleet
  8. Caproni Campini N.1

Question> EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

Question: Is there Wi-Fi on Mars?
Router decision: v2 score-based selection -> k=2
Top-3 retrieval scores: 10.609675, 9.011662, 8.923026
Weak-evidence flag: True (dev-calibrated warning; not proof of coverage/absence)
                         baseline (fixed k=8)                   proposed (router)
documents used           8                                      2
docs starting in window  3                                      2
prompt tokens            512                                    358
median retrieval ms      7.307                                  7.251
median routing ms        0.004                                  0.072
median generation ms     995.533                                703.961
median total ms          1011.316                               713.529
total min..max ms        999.884..1031.939                      695.532..726.960
answer                   yes                                    yes
answers match
Difference: proposed is 297.8 ms (29.4%) faster; tokens saved 30.1%. Gap exceeds observed spreads (descriptive check, not a significance test).
Proposed retrieved document titles:
  1. Weissenberg number
  2. Vastitas Borealis

Question> EXPLORATORY: the held-out set was inspected during earlier analyses; v1 remains the frozen headline result

Question: What is the Wi-Fi password on Mars?
Router decision: v2 score-based selection -> k=8
Top-3 retrieval scores: 10.609675, 9.011662, 8.923026
Weak-evidence flag: True (dev-calibrated warning; not proof of coverage/absence)
                         baseline (fixed k=8)                   proposed (router)
documents used           8                                      8
docs starting in window  3                                      3
prompt tokens            512                                    512
median retrieval ms      7.767                                  7.198
median routing ms        0.004                                  0.077
median generation ms     986.194                                987.542
median total ms          1001.787                               1002.888
total min..max ms        990.563..1008.974                      996.581..1019.535
answer                   No                                     No
answers match
Router chose the same k as the baseline for this question, so no saving is expected; any small time difference is measurement noise.
Observed median gap: 1.1 ms (0.1%; proposed slower); tokens saved 0.0%. No routing speedup claimed.
Proposed retrieved document titles:
  1. Weissenberg number
  2. Vastitas Borealis
  3. Apple Watch
  4. Voodoo Moon
  5. Mongolian Amateur Radio Society
  6. Krysten Ritter
  7. Dorsa Argentea Formation
  8. Hayden Panettiere

Question> 
```

The Mars questions are unsupported demonstrations. Both trigger the weak-evidence warning, yet generation still returns answers; the warning is not abstention or validated confidence in correctness. The two Mars questions retrieved identical scores but selected different k because the chosen hybrid retains the comparison-wording cap.

## Additional live examples: routing beyond two depths

Source: [user-supplied live transcript](live_compare_v2_additional_examples.txt), incorporated on 2026-11-25. These are five selected interactive examples, separate from the cached 500-question evaluation and the original four live comparisons. The transcript was preserved verbatim; its runtime configuration and repeat count were not independently verified for this update.

| Question | Selected k | Fixed k=8 tokens | V2 tokens | Baseline answer | V2 answer |
| --- | --- | --- | --- | --- | --- |
| When was the 1974 aluminum cent proposed? | 1 | 512 | 343 | 1973 | 1973 |
| How many 1974 aluminum cents were struck? | 2 | 512 | 512 | 1,571,167 | 1,571,167 |
| Who won the Sammy Baugh Trophy in the 1977 Stanford Cardinals football team? | 4 | 512 | 493 | Guy Benjamin | Guy Benjamin |
| Did the Nova Scotia Voyageurs win the 1976 Calder Cup? | 2 | 512 | 434 | yes | yes |
| Which NHL team was the parent club of the team that won the 1976 Calder Cup? | 8 | 512 | 512 | Philadelphia Flyers | Philadelphia Flyers |

The selected depths are **1, 2, 4, 2 and 8**, demonstrating live routing beyond k=2 and k=8. In particular, k=1 and k=4 retain baseline answer agreement in these examples. Across the five examples, selected documents fall from **40 to 17 (57.5%)** and prompt tokens from **2,560 to 2,294 (10.4%)**. All five answers match the baseline. Agreement is not a reference-answer accuracy score; the answers in this table have not been independently validated.

The document-count reduction is larger than the token reduction because the 512-token cap already truncates baseline context. Selecting k=2 for the second question, for example, still fills the input window and saves no prompt tokens. All four different-k comparisons are labeled within noise by the live output; the k=8 case provides no context saving. No reliable latency improvement is established by these examples.

**Updated conclusion:** V2 is capable of adaptive retrieval beyond the original k=2/k=8 rule. The cached evaluation includes k=3, k=4 and k=5 selections, and the additional live examples show k=1 and k=4 with baseline answer agreement. This supports broader routing capability and context efficiency in the observed examples, rather than an accuracy gain for every k. The examples remain exploratory; frozen v1 findings and cached v2 evaluation metrics are unchanged.

## Verification

Final unit-test command: PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider. Observed: 37 passed. Frozen v1 checksum passed. Frozen v2 source SHA-256: 18a1c19f4fc467f69b303939d3d9ccc0c7ab8a19110a74000d29b12f9db524df. Existing-file before/after content and metadata checks are in results/router_v2_file_audit.json.

No commit or push was performed. Original experimental files and the historical PROJECT_STATUS.md are preserved. The historical status file describes the earlier snapshot; this report describes the v2 extension.
