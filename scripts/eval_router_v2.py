"""A single exploratory held-out evaluation using stored answers exclusively."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import numpy as np
import pandas as pd
from src.retriever import BM25Retriever
from src.router_v2 import weak_evidence
from src.router_v2_utils import (ROOT, LABEL, read_json, frozen, make_policy, cache_records,
                                baseline_frame, cached_rows, mean_stats, random_mix, write_json)


def main():
    obj = frozen()
    if obj.get('status') != 'fully_frozen_before_heldout_scoring':
        raise RuntimeError('Coverage settings must be frozen first')
    # Exclusive ledger prevents rerunning even if an earlier invocation was interrupted.
    write_json('results/router_v2_heldout_run.json', {'label': LABEL, 'status': 'started',
               'frozen_sha256': hashlib.sha256((ROOT / 'results/router_v2_frozen.json').read_bytes()).hexdigest()}, exclusive=True)
    print(LABEL, flush=True)
    data = read_json('data/processed/heldout.json')
    ret = BM25Retriever(data)
    ranked = [ret.rank(q['question'], 8) for q in data]
    base = baseline_frame('results/baseline_per_question_heldout.csv')
    selected = cached_rows(data, ranked, make_policy(obj['chosen_parameters']), base, cache_records())
    selected['label'] = LABEL
    selected['weak_evidence'] = [weak_evidence([d['score'] for d in docs], obj['coverage']['threshold_top1']) for docs in ranked]
    selected['top3_scores'] = [str([d['score'] for d in docs[:3]]) for docs in ranked]
    selected['system'] = 'router_v2'
    # Historical gen_ms are omitted to prevent treating cache times as new timing evidence.
    selected = selected.drop(columns=['gen_ms', 'ret_ms'], errors='ignore')
    stats = mean_stats(selected)
    b8 = base.xs(8, level='k').set_index('id').loc[selected.id]
    saved = float(1 - stats['tokens'] / b8.tokens_used.mean())
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(selected), size=(10000, len(selected)))
    v1 = pd.read_csv(ROOT / 'results/proposed_per_question_heldout.csv').set_index('id').loc[selected.id]
    mix, fraction = random_mix(base, stats['tokens'])
    refs = {'fixed_k8': b8, 'fixed_k4': base.xs(4, level='k').set_index('id').loc[selected.id], 'v1': v1}
    if mix is not None:
        refs['random_k2_k8'] = mix.loc[selected.id]
    intervals = []
    for name, ref in refs.items():
        for metric in ['f1', 'em', 'tokens_used']:
            delta = selected[metric].to_numpy() - ref[metric].to_numpy()
            lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
            intervals.append({'label': LABEL, 'reference': name, 'metric': metric,
                              'difference': delta.mean(), 'ci_low': lo, 'ci_high': hi,
                              'interpretation': 'no clear difference' if lo <= 0 <= hi else
                              ('higher' if lo > 0 else 'lower')})
    selected.to_csv(ROOT / 'results/router_v2_heldout.csv', index=False)
    pd.DataFrame(intervals).to_csv(ROOT / 'results/router_v2_heldout_intervals.csv', index=False)
    pd.DataFrame([{'label': LABEL, **stats, 'share_tokens_saved_vs_k8': saved,
                   'random_fraction_k2': fraction}]).to_csv(ROOT / 'results/router_v2_heldout_summary.csv', index=False)
    types = selected.groupby('type').agg(n=('id','size'), f1=('f1','mean'), em=('em','mean'), tokens=('tokens_used','mean')).reset_index()
    types.insert(0, 'label', LABEL)
    types.to_csv(ROOT / 'results/router_v2_heldout_by_type.csv', index=False)
    write_json('results/router_v2_heldout_run.json', {'label': LABEL, 'status': 'complete',
               'frozen_sha256': hashlib.sha256((ROOT / 'results/router_v2_frozen.json').read_bytes()).hexdigest()})
    print('Held-out summary:', stats, 'share tokens saved vs k8:', saved)
    print(pd.DataFrame(intervals).drop(columns='label').to_string(index=False))
    print('By gold type (analysis only):\n' + types.drop(columns='label').to_string(index=False))
    if mix is None:
        print('Random k2/k8 same-budget comparison unavailable: target outside achievable token interval.')
    else:
        print('Random mixture weight is matched to aggregate held-out token usage, not optimized for held-out F1; bootstrap conditions on this weight.')


if __name__ == '__main__':
    main()
