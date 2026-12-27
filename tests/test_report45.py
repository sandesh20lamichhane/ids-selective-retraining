"""Checks for src/paper2/report45.py on synthetic stream records (no model is fitted)."""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper2 import main45 as M, report45 as RP  # noqa: E402

POLS = [f'T1:{x}' for x in M.T1_POLICIES] + ['T2:triggered', 'T2:periodic', 'T0:triggered', 'T0:periodic']


def record(rng, s, control=True, constant_score=False):
    pol = {}
    for p in POLS:
        d = {k: float(rng.random()) for k in RP.OPS}
        d.update(labels=1000, unused_budget=1500, all_bal_acc=float(rng.uniform(0.8, 0.9)))
        for sub, n in (('all', 60000), ('drift', 40000), ('noonset', 56000), ('unseen', 5000)):
            d[f'{sub}_num'], d[f'{sub}_n'] = int(rng.integers(100, 400)), n
        pol[p] = d
    trig = {t: dict(fires=[3, 11, 21], purchases=[3, 11]) for t in ('T1', 'T2', 'T0')}
    score = np.zeros(30) if constant_score else rng.random(30)
    return dict(stream=s, policies=pol, trig=trig,
                control={t: dict(fires=[12]) for t in ('T1', 'T2', 'T0')} if control else {},
                score_fixed={'mean': list(score), 'topk': list(score)},
                frozen_cost=list(rng.random(30)), frozen_recall=list(rng.random(30)))


def build(no_control_ds=None, constant_ds=None):
    rng = np.random.default_rng(0)
    R = {ds: [record(rng, s, control=ds != no_control_ds, constant_score=ds == constant_ds) for s in range(5)]
         for ds, *_ in M.PRIMARY}
    return R, {ds: lab for ds, _, lab, _ in M.PRIMARY}


def test_dataset_without_controls_is_missing():
    R, _ = build(no_control_ds='kitsune')
    T = RP.diagnostics_report(R)['tests'].set_index('test')
    row = T.loc['T1: real - control detection rate']
    assert row['n'] == 7 and row['missing'] == 1 and row['unavailable_datasets'] == 'kitsune'
    C = RP.diagnostics_report(R)['dataset_controls']
    assert not C[(C.dataset == 'kitsune')].available.any()


def test_undefined_spearman_counted():
    R, _ = build(constant_ds='ctu_13')
    D = RP.diagnostics_report(R)
    T = D['tests'].set_index('test').loc['T1: dataset mean Spearman vs 0']
    assert T['missing'] == 1 and T['undefined_streams'] == 5 and T['n'] == 7


def test_event_counts_and_delay():
    R, _ = build()
    E = RP.diagnostics_report(R)['dataset_events']
    # fires at 11 and 21: both events detected with delay 1; only the fire at 11 bought labels
    assert (E.detected == 10).all() and (E.with_budget == 5).all() and (E.mean_delay == 1).all()
    assert (E.quiet_fires_per_100 == 10).all()


def test_primary_tables_match_frozen_tests():
    R, labs = build()
    T, H1, rng_, S2L = RP.primary_report(R, labs)     # asserts p-values equal the frozen table
    assert {'n', 'm', 'zeros', 'missing', 'min', 'max'} <= set(T.columns) and len(H1) == 8


def test_subset_with_no_rows_is_counted():
    R, labs = build()
    R['cicids2017'][0]['policies']['T1:triggered']['unseen_n'] = 0
    d1 = M.dataset_diffs(R, 'T1:periodic', 'T1:triggered')
    S, _ = RP.sensitivity_report(R, labs, d1)
    assert 'subset: 1' in S.set_index('test').loc['H1 on unseen rows/windows', 'note']


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
