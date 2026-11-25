"""Fit DEV coverage diagnostics, freeze them, then score held-out once (no LM)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from src.retriever import BM25Retriever
from src.router_v2 import evidence_features, weak_evidence
from src.router_v2_utils import ROOT, LABEL, read_json, frozen, write_json

CAVEAT = ("External questions are HotpotQA-style with supporting titles absent from the tested corpus; "
          "this does not establish detection of totally unrelated questions. In-corpus does not guarantee answerability. "
          "Gold-title filtering makes this an artificial, selected-negative coverage test.")


def matrix(questions, retriever):
    return pd.DataFrame([evidence_features([d['score'] for d in retriever.rank(q['question'], 8)]) for q in questions])


def external_sample(external, titles, used, n=500):
    chosen = []
    for q in external:
        if q['id'] not in used and set(q['gold_titles']).isdisjoint(titles):
            chosen.append(q)
            if len(chosen) == n:
                return chosen
    raise RuntimeError(f"Only {len(chosen)} eligible external questions; need {n}; no substitutions permitted")


def metrics(split, x, y, model, threshold):
    top = x.top1.to_numpy()
    weak = np.array([weak_evidence([s], threshold) for s in top])
    prob = model.predict_proba(x)[:, 1]
    return {"split": split, "label": LABEL if split == 'heldout' else 'DEV (fit-set diagnostics)',
            "n_in_corpus": int(y.sum()), "n_external": int((y == 0).sum()),
            "auc_top1": roc_auc_score(y, top), "auc_logistic": roc_auc_score(y, prob),
            "weak_threshold_top1": threshold, "false_flag_in_corpus": weak[y == 1].mean(),
            "flag_rate_external": weak[y == 0].mean(), "caveat": CAVEAT}


def main():
    obj = frozen()
    if 'coverage' in obj or (ROOT / 'results/coverage_check_v2.csv').exists():
        raise RuntimeError('Coverage already frozen/evaluated; refusing to rerun')
    dev = read_json('data/processed/subset.json')
    # Held-out membership IDs are used only for exclusion, never for threshold/model fitting.
    held_ids = {q['id'] for q in read_json('data/processed/heldout.json')}
    excluded = {q['id'] for q in dev} | held_ids
    with open(ROOT / 'configs/default.yaml') as f:
        cfg = yaml.safe_load(f)['data']
    print('Loading HotpotQA validation; no language model will be loaded.', flush=True)
    ds = load_dataset(cfg['hf_name'], cfg['hf_config'], split=cfg['hf_split'],
                      cache_dir=str(ROOT / 'data/raw/coverage_v2_hf'))
    external = [{'id': q['id'], 'question': q['question'],
                 'gold_titles': sorted(set(q['supporting_facts']['title']))}
                for q in ds if q['id'] not in excluded]
    random.Random(42).shuffle(external)
    dev_ret = BM25Retriever(dev)
    dev_ext = external_sample(external, {d['title'] for d in dev_ret.docs}, set())
    print('Scoring dev in-corpus and external questions...', flush=True)
    xd = pd.concat([matrix(dev, dev_ret), matrix(dev_ext, dev_ret)], ignore_index=True)
    yd = np.r_[np.ones(len(dev)), np.zeros(len(dev_ext))]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    model.fit(xd, yd)
    fpr, tpr, thresholds = roc_curve(yd, xd.top1)
    valid = np.isfinite(thresholds) & (thresholds > 0)
    candidates = np.where(valid)[0]
    best = candidates[np.argmax((tpr - fpr)[valid])]
    threshold = float(thresholds[best])
    scaler, lr = model.steps[0][1], model.steps[1][1]
    obj['coverage'] = {'threshold_top1': threshold,
                       'threshold_criterion': 'Maximize dev TPR minus FPR for top1 coverage classification; positive = in-corpus.',
                       'features': list(xd.columns), 'scaler_mean': scaler.mean_.tolist(),
                       'scaler_scale': scaler.scale_.tolist(), 'coefficients': lr.coef_[0].tolist(),
                       'intercept': float(lr.intercept_[0]), 'dev_external_ids': [q['id'] for q in dev_ext],
                       'seed': 42, 'caveat': CAVEAT,
                       'heldout_access_before_freeze': 'Membership IDs only, to exclude held-out questions from external samples.'}
    obj['status'] = 'fully_frozen_before_heldout_scoring'
    write_json('results/router_v2_frozen.json', obj)
    print('Coverage threshold/model frozen before held-out retrieval or scoring.', flush=True)
    rows = [metrics('dev', xd, yd, model, threshold)]
    print(LABEL, flush=True)
    held = read_json('data/processed/heldout.json')
    held_ret = BM25Retriever(held)
    held_ext = external_sample(external, {d['title'] for d in held_ret.docs}, {q['id'] for q in dev_ext})
    print('Scoring held-out in-corpus and a disjoint external sample...', flush=True)
    xh = pd.concat([matrix(held, held_ret), matrix(held_ext, held_ret)], ignore_index=True)
    yh = np.r_[np.ones(len(held)), np.zeros(len(held_ext))]
    rows.append(metrics('heldout', xh, yh, model, threshold))
    pd.DataFrame(rows).to_csv(ROOT / 'results/coverage_check_v2.csv', index=False)
    write_json('results/coverage_samples_v2.json', {'label': LABEL, 'seed': 42,
               'dev_external_ids': [q['id'] for q in dev_ext], 'heldout_external_ids': [q['id'] for q in held_ext],
               'dev_gold_title_overlap': sum(bool(set(q['gold_titles']) & {d['title'] for d in dev_ret.docs}) for q in dev_ext),
               'heldout_gold_title_overlap': sum(bool(set(q['gold_titles']) & {d['title'] for d in held_ret.docs}) for q in held_ext)})
    print(pd.DataFrame(rows).drop(columns=['label','caveat']).to_string(index=False))
    print(CAVEAT)
    print('Dev AUC is evaluated on the fit set and is optimistic; held-out parameters were not refit.')


if __name__ == '__main__':
    main()
