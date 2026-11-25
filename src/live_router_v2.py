"""Live-only diagnostics around the frozen v2 policy; no model loading here."""
from src.router_v2 import weak_evidence
from src.router_v2_utils import frozen, make_policy


class ObservedV2Policy:
    name = 'observed_router_v2'

    def __init__(self, policy, threshold):
        self.policy = policy
        self.threshold = threshold
        self.last_diagnostics = {}

    def choose(self, question, docs):
        k = self.policy.choose(question, docs)
        scores = [d['score'] for d in docs]
        self.last_diagnostics = {'router_version': 'v2', 'top3_scores': scores[:3],
                                 'weak_evidence': weak_evidence(scores, self.threshold)}
        return k


def load_live_policy():
    obj = frozen()
    if obj.get('status') != 'fully_frozen_before_heldout_scoring':
        raise RuntimeError('Run DEV tuning and coverage calibration before the v2 demo')
    return ObservedV2Policy(make_policy(obj['chosen_parameters']), obj['coverage']['threshold_top1'])
