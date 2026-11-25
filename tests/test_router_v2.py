import pytest
from src.router_v2 import ScoreCutoffRouter, HybridRouter, evidence_features, weak_evidence


def docs(scores):
    return [{'score': s} for s in scores]


@pytest.mark.parametrize('n', [6, 7])
def test_grid_snapping(n):
    assert ScoreCutoffRouter(.5).choose('', docs([10]*n + [1]*(8-n))) == 5


def test_cutoff_monotonic():
    ranked = docs([10,9,8,7,6,5,4,3])
    choices = [ScoreCutoffRouter(t/100).choose('', ranked) for t in range(30, 96, 5)]
    assert choices == sorted(choices, reverse=True)
    assert len(set(choices)) > 1


@pytest.mark.parametrize('cap', [2, 3])
def test_hybrid_cap(cap):
    router = HybridRouter(.3, cap)
    ranked = docs([10]*8)
    assert router.choose('Are both authors?', ranked) == cap
    assert router.choose('Who wrote the book?', ranked) == 8
    assert router.choose('Are both authors?', docs([10,1,1,1,1,1,1,1])) == 1


@pytest.mark.parametrize('scores', [[], [0]*8, [-1,-2,-3]])
def test_nonpositive_guard(scores):
    assert ScoreCutoffRouter(.5).choose('', docs(scores)) == 1
    assert weak_evidence(scores, 0)


def test_weak_evidence_threshold():
    assert weak_evidence([9,8,7], 10) is True
    assert weak_evidence([10,8,7], 10) is False
    assert weak_evidence([11,8,7], 10) is False
    assert evidence_features([])['top1'] == 0
    assert evidence_features([10,5])['gap12'] == .5


def test_nonfinite_evidence_rejected():
    with pytest.raises(ValueError):
        evidence_features([float('nan')])


def test_live_diagnostics_and_uncached_measurement():
    from src.live_router_v2 import ObservedV2Policy
    from src.pipeline import AdaptiveRAG, FixedK
    from scripts.live_compare import compare, render
    from tests.test_live_compare import FakeRet, FakeGen
    ret, gen = FakeRet(), FakeGen()
    baseline = AdaptiveRAG(ret, gen, FixedK(8))
    proposed = AdaptiveRAG(ret, gen, ObservedV2Policy(ScoreCutoffRouter(.8), threshold=9))
    rows = compare(baseline, proposed, 'Who wrote this?', 2)
    assert rows['proposed'][0]['k'] == 2
    assert rows['proposed'][0]['top3_scores'] == [8,7,6]
    assert rows['proposed'][0]['weak_evidence'] is True
    text = render('Who wrote this?', rows)
    assert 'v2 score-based selection -> k=2' in text
    assert 'Top-3 retrieval scores: 8.000000, 7.000000, 6.000000' in text
    assert 'Weak-evidence flag: True' in text
    assert 'EXPLORATORY:' in text
    assert len({qid for qid, _ in gen.calls}) == 4


def test_cached_evaluation_stops_on_missing_or_mismatched_answer():
    import pandas as pd
    from src.router_v2_utils import cached_rows
    q = [{'id': 'question-id', 'question': 'Who wrote this?'}]
    ranked = [[{'title': 'A', 'score': 10}]]
    base = pd.DataFrame([{'id': 'question-id', 'k': 1, 'pred': 'answer',
                          'tokens_used': 10}]).set_index(['id','k'], drop=False)
    policy = ScoreCutoffRouter(.5)
    with pytest.raises(RuntimeError, match='question-id.*k=1.*cache_present=False'):
        cached_rows(q, ranked, policy, base, {})
    cache = {'question-id|A': {'answer': 'answer', 'tokens_used': 10}}
    assert cached_rows(q, ranked, policy, base, cache).iloc[0]['pred'] == 'answer'
    with pytest.raises(RuntimeError, match='baseline_present=False'):
        cached_rows(q, ranked, policy, base.iloc[:0], cache)
    cache['question-id|A']['answer'] = 'different'
    with pytest.raises(RuntimeError, match='disagreement'):
        cached_rows(q, ranked, policy, base, cache)
    with pytest.raises(RuntimeError, match='length mismatch'):
        cached_rows(q, [], policy, base, cache)


def test_frozen_source_mismatch_aborts(monkeypatch):
    import src.router_v2_utils as utils
    monkeypatch.setattr(utils, 'read_json', lambda _: {'source_sha256': 'old'})
    monkeypatch.setattr(utils, 'source_sha', lambda: 'new')
    with pytest.raises(RuntimeError, match='SHA-256'):
        utils.frozen()


@pytest.mark.parametrize('missing', ['cache', 'baseline'])
def test_cached_evaluation_stops_on_missing_answer(missing):
    import pandas as pd
    from src.router_v2_utils import cached_rows
    frame = pd.DataFrame([{'id':'question-id', 'k':1, 'pred':'answer', 'tokens_used':10}]).set_index(['id','k'], drop=False)
    cache = {'question-id|Title': {'answer':'answer', 'tokens_used':10}}
    if missing == 'cache':
        cache.clear()
    else:
        frame = frame.iloc[:0]
    with pytest.raises(RuntimeError, match=r'Missing stored answer: id=question-id, k=1, titles='):
        cached_rows([{'id':'question-id', 'question':'Who?'}],
                    [[{'title':'Title', 'score':10}]], ScoreCutoffRouter(.5), frame, cache)


def test_cache_baseline_disagreement_aborts():
    import pandas as pd
    from src.router_v2_utils import cached_rows
    frame = pd.DataFrame([{'id':'q', 'k':1, 'pred':'answer', 'tokens_used':10}]).set_index(['id','k'], drop=False)
    with pytest.raises(RuntimeError, match='Cache/baseline disagreement'):
        cached_rows([{'id':'q','question':'Who?'}], [[{'title':'T','score':10}]],
                    ScoreCutoffRouter(.5), frame, {'q|T':{'answer':'stale', 'tokens_used':10}})


def test_frozen_hash_mismatch_aborts(monkeypatch):
    import src.router_v2_utils as utils
    monkeypatch.setattr(utils, 'read_json', lambda path: {'source_sha256':'wrong'})
    with pytest.raises(RuntimeError, match='differs from frozen SHA-256'):
        utils.frozen()
